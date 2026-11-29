"""Thông tin sinh viên, kế hoạch và bảng tổng hợp kết quả dùng chung cho Excel và báo cáo."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LOGS = ROOT / "logs"

MEMBERS = [
    ("Phan Đồng Minh Quân", "3123580038", "Cá nhân", 1.0),
]

# (giai đoạn, nhiệm vụ chính, chủ trì, phối hợp, sản phẩm)
STAGES = [
    ("Khảo sát mã mẫu và chuẩn bị dữ liệu",
     "Đọc 13 notebook Keras của giảng viên, xác định notebook nào dùng Keras, chuẩn bị MNIST, FER2013, ảnh tay và ảnh xe",
     "Danh sách notebook cần chuyển và thư mục data/"),
    ("Xây dựng module chuyển đổi dùng chung",
     "Viết src/keras_compat.py: khởi tạo trọng số như Keras, vòng huấn luyện tương đương model.fit, evaluate, summary",
     "src/keras_compat.py"),
    ("Chuyển các mạng MLP và CNN",
     "Func_apxm_MLP, MNIST_MLP, MNIST_CNN, Gender CNN, Emotion CNN; kiểm tra số tham số khớp Keras",
     "6 notebook PyTorch"),
    ("Chuyển CNN-LSTM, SegNet và phát hiện xe",
     "Thay TimeDistributed bằng gộp trục thời gian, viết lại SegNet và mạng tích chập hoàn toàn cho bản đồ nhiệt",
     "3 notebook PyTorch"),
    ("Chuyển notebook nhập môn và Training Utilities",
     "Getting started, Iris, Colab; ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, tăng cường ảnh",
     "5 notebook PyTorch và các lớp callback"),
    ("Chạy thực nghiệm và đối chiếu với Keras",
     "Chạy toàn bộ notebook trên CPU, ghi log từng epoch, so sánh với kết quả in trong notebook Keras gốc",
     "Notebook có output, logs/, results/"),
    ("Báo cáo, nhật ký và README",
     "Viết báo cáo, lập kế hoạch và nhật ký thực nghiệm, hướng dẫn chạy lại",
     "Báo cáo, Excel, README"),
]

# Kết quả Keras in sẵn trong notebook của giảng viên (chạy trên GPU)
KERAS_REF = {
    "Func_apxm_MLP": "Chỉ vẽ đồ thị, không in số",
    "MNIST_MLP": "Accuracy 96,48% (30 epoch)",
    "MNIST_CNN": "Accuracy 98,84% (30 epoch)",
    "2_Human_Gender_CNN": "Accuracy 82,64% (30 epoch)",
    "4_Human_Gender_CNN_callbacks": "Accuracy 87,73% (epoch 27/32)",
    "3_Emotion_Reg_CNN": "Accuracy 59,54% (15 epoch)",
    "4_Emotion_Reg_CNN_augment": "Accuracy 61,63% (57 epoch)",
    "MNIST_CNN_LSTM": "MAE 0,650 (30 epoch, 60.000 dãy)",
    "1_segnet": "Pixel accuracy 77,32% (15 epoch)",
    "2_obj_detection": "Accuracy 95,23% (5 epoch)",
}

ORDER = [
    ("0. Getting Started/getting_started.ipynb", None, "Kiểm tra phiên bản và thiết bị", "Không"),
    ("0. Getting Started/Iris_Bayesian_decision_making.ipynb", None, "Quyết định Bayes (sklearn)", "Không"),
    ("colab_getting_started.ipynb", None, "Hướng dẫn Colab", "Không"),
    ("1. MLP/Func_apxm_MLP.ipynb", "Func_apxm_MLP", "MLP xấp xỉ hàm Gaussian", "Có"),
    ("1. MLP/MNIST_MLP.ipynb", "MNIST_MLP", "MLP phân loại MNIST", "Có"),
    ("2. CNN + MLP/1_MNIST_CNN.ipynb", "MNIST_CNN", "CNN phân loại MNIST", "Có"),
    ("2. CNN + MLP/2_Human_Gender_CNN.ipynb", "2_Human_Gender_CNN", "CNN phân loại giới tính", "Có"),
    ("2. CNN + MLP/3_Emotion_Reg_CNN.ipynb", "3_Emotion_Reg_CNN", "CNN nhận diện biểu cảm", "Có"),
    ("3. CNN + LSTM/MNIST_CNN_LSTM.ipynb", "MNIST_CNN_LSTM", "CNN + LSTM cộng chữ số", "Có"),
    ("4. Training Utilities/2_Human_Gender_CNN.ipynb", "4_Human_Gender_CNN_callbacks", "Callback huấn luyện", "Có"),
    ("4. Training Utilities/3_Emotion_Reg_CNN.ipynb", "4_Emotion_Reg_CNN_augment", "Tăng cường ảnh + EarlyStopping", "Có"),
    ("5. Others/1_segnet.ipynb", "1_segnet", "SegNet phân đoạn bàn tay", "Có"),
    ("5. Others/2_obj_detection.ipynb", "2_obj_detection", "Phát hiện ô tô", "Có"),
]


def load(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x, d=2):
    return f"{100 * x:.{d}f}%".replace(".", ",")


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def thousands(n):
    return f"{int(n):,}".replace(",", ".")


def pytorch_result(name, r):
    """Chuỗi mô tả kết quả PyTorch ngắn gọn cho bảng."""
    if r is None:
        return "Chưa chạy"
    if name == "Func_apxm_MLP":
        return f"MSE test nhỏ nhất {r['best_test_mse']:.2e}".replace(".", ",")
    if name in ("2_Human_Gender_CNN", "4_Human_Gender_CNN_callbacks"):
        if not r.get("data_available"):
            return "Không có dữ liệu WIKI"
        extra = f", checkpoint epoch {r['best_epoch']}" if "best_epoch" in r else ""
        return f"Accuracy {pct(r['test_acc'])} ({r['epochs']} epoch{extra})"
    if name == "MNIST_CNN_LSTM":
        return f"MAE {num(r['test_mae'])} ({r['epochs']} epoch, {thousands(r['train_size'])} dãy)"
    if name == "1_segnet":
        return f"Pixel accuracy {pct(r['test_pixel_acc'])} ({r['epochs']} epoch)"
    if name == "2_obj_detection":
        return f"Accuracy {pct(r['test_acc_keras_rule'])} ({r['epochs']} epoch)"
    return f"Accuracy {pct(r['test_acc'])} ({r['epochs']} epoch)"


def epoch_rows(log_name):
    p = LOGS / f"{log_name}.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Log từng epoch in trong notebook Keras của giảng viên (trích bằng tay ra keras_history.json)
KERAS_HIST = json.loads((ROOT / "tools" / "keras_history.json").read_text(encoding="utf-8"))

# (khóa kết quả, khóa log Keras, epoch Keras để so, chỉ số, ghi chú)
SAME_EPOCH = [
    ("MNIST_MLP", "MNIST_MLP", 30, "val_loss", "Cùng 30 epoch"),
    ("MNIST_CNN", "MNIST_CNN", 15, "val_loss", "Cùng 15 epoch"),
    ("3_Emotion_Reg_CNN", "Emotion_CNN", 4, "val_acc", "Cùng 4 epoch"),
    ("4_Emotion_Reg_CNN_augment", "Emotion_CNN_augment", 2, "val_acc", "Cùng 2 epoch"),
    ("MNIST_CNN_LSTM", "MNIST_CNN_LSTM", 2, "val_loss",
     "Cùng khoảng 940 bước cập nhật (10 epoch × 94 batch so với 2 epoch × 469 batch)"),
    ("1_segnet", "SegNet", 3, "val_acc", "Cùng 3 epoch"),
    ("2_Human_Gender_CNN", "Gender", None, "val_acc", "Cùng epoch"),
    ("4_Human_Gender_CNN_callbacks", "Gender_callbacks", None, "val_acc", "Cùng epoch của checkpoint tốt nhất"),
    ("2_obj_detection", "Car_detection", 5, "val_acc", "Cùng 5 epoch"),
]

PT_FIELD = {"val_loss": "test_loss", "val_acc": "test_acc"}


def same_epoch_rows():
    """Trả về các dòng so sánh PyTorch và Keras tại cùng thời điểm huấn luyện."""
    rows = []
    for key, kkey, ep, metric, note in SAME_EPOCH:
        r = json.loads((RES / f"{key}.json").read_text(encoding="utf-8")) if (RES / f"{key}.json").exists() else None
        if r is None or r.get("data_available") is False:
            continue
        if ep is None:
            ep = r.get("best_epoch", r.get("epochs"))
            note = f"{note} ({ep})"
        kv = KERAS_HIST[kkey][ep - 1][metric]
        if key == "MNIST_CNN_LSTM":
            pv, label = r["test_mae"], "MAE kiểm thử"
        elif key == "1_segnet":
            pv, label = r["test_pixel_acc"], "Pixel accuracy kiểm thử"
        elif key == "2_obj_detection":
            pv, label = r["test_acc_keras_rule"], "Accuracy kiểm thử"
        elif metric == "val_loss":
            pv, label = r["test_loss"], "Loss kiểm thử"
        else:
            pv, label = r["test_acc"], "Accuracy kiểm thử"
        fmt = pct if metric == "val_acc" else (lambda v: num(v, 4))
        rows.append((key, label, fmt(pv), fmt(kv), note))
    return rows
