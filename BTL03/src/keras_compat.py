"""Các hàm dùng chung khi chuyển notebook Keras của học phần sang PyTorch.

Mục tiêu là để mạng PyTorch được khởi tạo và huấn luyện giống Keras nhất có thể:
- Keras khởi tạo Dense/Conv2D bằng glorot_uniform, bias bằng 0; PyTorch mặc định dùng kaiming_uniform.
- Keras LSTM: kernel glorot_uniform, recurrent_kernel orthogonal, bias 0 và bias cổng quên bằng 1.
- Keras BatchNormalization: momentum 0.99, epsilon 1e-3 (PyTorch: momentum 0.1, eps 1e-5).
- Keras Adam: epsilon 1e-7 (PyTorch: 1e-8).
- model.fit(): xáo trộn dữ liệu mỗi epoch, đánh giá validation_data cuối mỗi epoch, trả về history.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"
FIGS = ROOT / "figures"
for _d in (LOGS, RESULTS, CKPT, FIGS):
    _d.mkdir(exist_ok=True)


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def keras_init(model):
    """Khởi tạo trọng số theo mặc định của Keras."""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            m.momentum, m.eps = 0.01, 1e-3
        elif isinstance(m, nn.LSTM):
            for name, p in m.named_parameters():
                if "weight_ih" in name:
                    for k in range(4):
                        nn.init.xavier_uniform_(p.data[k * m.hidden_size:(k + 1) * m.hidden_size])
                elif "weight_hh" in name:
                    for k in range(4):
                        nn.init.orthogonal_(p.data[k * m.hidden_size:(k + 1) * m.hidden_size])
                elif "bias_ih" in name:
                    nn.init.zeros_(p)
                    p.data[m.hidden_size:2 * m.hidden_size] = 1.0  # unit_forget_bias=True
                elif "bias_hh" in name:
                    # Keras chỉ có một vector bias; giữ bias_hh = 0 và không học để số tham số khớp Keras
                    nn.init.zeros_(p)
                    p.requires_grad_(False)
    return model


def count_params(model, trainable=True):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable))


def keras_adam(params, lr):
    return torch.optim.Adam(params, lr=lr, eps=1e-7)


def summary(model, input_shape):
    """In bảng kích thước đầu ra từng tầng, tương tự model.summary() của Keras."""
    rows, hooks = [], []

    def hook(mod, inp, out):
        if len(list(mod.children())) == 0:
            shape = tuple(out[0].shape) if isinstance(out, tuple) else tuple(out.shape)
            n = sum(p.numel() for p in mod.parameters(recurse=False))
            rows.append((mod.__class__.__name__, shape, n))

    for m in model.modules():
        hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    model.train(was_training)
    for h in hooks:
        h.remove()
    print(f"{'Tầng':<22}{'Kích thước đầu ra':<30}{'Số tham số':>12}")
    print("=" * 64)
    for name, shape, n in rows:
        print(f"{name:<22}{str(shape):<30}{n:>12,}")
    print("=" * 64)
    print(f"Tổng tham số: {count_params(model, trainable=False):,}")
    print(f"Tham số huấn luyện được: {count_params(model):,}")


class EarlyStopping:
    """Giống keras.callbacks.EarlyStopping(monitor='val_loss', patience=p)."""

    def __init__(self, patience=5, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.wait, self.stopped_epoch = np.inf, 0, None

    def on_epoch_end(self, epoch, logs, model, optimizer):
        if logs["val_loss"] < self.best - self.min_delta:
            self.best, self.wait = logs["val_loss"], 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                return True
        return False


class ModelCheckpoint:
    """Giống keras.callbacks.ModelCheckpoint(monitor='val_loss', save_best_only=True)."""

    def __init__(self, pattern):
        self.pattern, self.best, self.best_path = pattern, np.inf, None

    def on_epoch_end(self, epoch, logs, model, optimizer):
        if logs["val_loss"] < self.best:
            self.best = logs["val_loss"]
            path = Path(str(self.pattern).format(epoch=epoch, **logs))
            torch.save(model.state_dict(), path)
            self.best_path = path
            print(f"  ModelCheckpoint: val_loss cải thiện, lưu {path.name}")
        return False


class ReduceLROnPlateau:
    """Bọc torch.optim.lr_scheduler.ReduceLROnPlateau với tham số như Keras."""

    def __init__(self, optimizer, factor=0.1, patience=5, min_lr=1e-4):
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr)

    def on_epoch_end(self, epoch, logs, model, optimizer):
        self.sched.step(logs["val_loss"])
        return False


class CSVLogger:
    """Ghi lịch sử từng epoch ra CSV (thay cho TensorBoard khi máy không có tensorboard)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.write_text("", encoding="utf-8")
        self.header = False

    def on_epoch_end(self, epoch, logs, model, optimizer):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not self.header:
                w.writerow(["epoch"] + list(logs))
                self.header = True
            w.writerow([epoch] + [f"{v:.6g}" if isinstance(v, float) else v for v in logs.values()])
        return False


def _batches(n, batch_size, shuffle, gen):
    idx = gen.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def evaluate(model, x, y, loss_fn, metric_fn=None, batch_size=256):
    """Giống model.evaluate(): trả về (loss, metric) trung bình theo mẫu."""
    model.eval()
    tot_loss, tot_metric, n = 0.0, 0.0, len(x)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb, yb = x[i:i + batch_size], y[i:i + batch_size]
            out = model(xb)
            tot_loss += loss_fn(out, yb).item() * len(xb)
            if metric_fn is not None:
                tot_metric += metric_fn(out, yb) * len(xb)
    return tot_loss / n, (tot_metric / n if metric_fn is not None else None)


def predict(model, x, batch_size=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            outs.append(model(x[i:i + batch_size]))
    return torch.cat(outs)


def fit(model, x_train, y_train, loss_fn, optimizer, epochs, batch_size,
        validation_data=None, metric_fn=None, callbacks=(), augment=None,
        steps_per_epoch=None, seed=42, verbose=True, log_name=None):
    """Vòng huấn luyện tương đương model.fit() / model.fit_generator() của Keras.

    x_train, y_train là tensor trên CPU. metric_fn(out, y) trả về độ chính xác của batch.
    augment(xb) (nếu có) biến đổi ngẫu nhiên batch ảnh, giống ImageDataGenerator.flow().
    """
    import os
    smoke = int(os.environ.get("BTL03_SMOKE_STEPS", "0"))  # chỉ dùng khi kiểm tra nhanh mã nguồn
    if smoke:
        steps_per_epoch = smoke
    gen = np.random.default_rng(seed)
    history = {"loss": [], "val_loss": []}
    if metric_fn is not None:
        history.update({"acc": [], "val_acc": []})
    history["lr"], history["seconds"] = [], []
    logger = CSVLogger(LOGS / f"{log_name}.csv") if log_name else None
    n = len(x_train)
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        seen, tot_loss, tot_metric, steps = 0, 0.0, 0.0, 0
        for idx in _batches(n, batch_size, True, gen):
            xb, yb = x_train[idx], y_train[idx]
            if augment is not None:
                xb = augment(xb)
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * len(idx)
            if metric_fn is not None:
                tot_metric += metric_fn(out.detach(), yb) * len(idx)
            seen += len(idx)
            steps += 1
            if steps_per_epoch is not None and steps >= steps_per_epoch:
                break
        logs = {"loss": tot_loss / seen}
        if metric_fn is not None:
            logs["acc"] = tot_metric / seen
        if validation_data is not None:
            vl, vm = evaluate(model, *validation_data, loss_fn, metric_fn)
            logs["val_loss"] = vl
            if metric_fn is not None:
                logs["val_acc"] = vm
        logs["lr"] = optimizer.param_groups[0]["lr"]
        logs["seconds"] = time.time() - t0
        for k, v in logs.items():
            history.setdefault(k, []).append(v)
        if verbose:
            print(f"Epoch {epoch}/{epochs} - " + " - ".join(
                f"{k}: {v:.4f}" if k != "seconds" else f"{v:.1f}s" for k, v in logs.items() if k != "lr"))
        stop = False
        for cb in ([logger] if logger else []) + list(callbacks):
            stop = cb.on_epoch_end(epoch, logs, model, optimizer) or stop
        if stop:
            print(f"EarlyStopping: dừng sau epoch {epoch}")
            break
    history["total_seconds"] = time.time() - t_start
    return history


def save_result(name, **kwargs):
    """Lưu kết quả cuối của một notebook để tổng hợp vào báo cáo và Excel."""
    kwargs["notebook"] = name
    kwargs["torch"] = torch.__version__
    kwargs["threads"] = torch.get_num_threads()
    kwargs["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(kwargs, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return None


def accuracy_onehot(out, y):
    """Tương đương metrics=['accuracy'] với softmax + one-hot của Keras (y là chỉ số lớp)."""
    return (out.argmax(1) == y).float().mean().item()
