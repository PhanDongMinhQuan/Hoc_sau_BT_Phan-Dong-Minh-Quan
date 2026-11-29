"""Tạo 13 notebook PyTorch tương ứng 1-1 với thư mục examples của giảng viên."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import os, sys, time
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src' / 'keras_compat.py').exists())
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from keras_compat import *

torch.set_num_threads(int(os.environ.get('BTL03_THREADS', '4')))
set_seed(42)
print('PyTorch', torch.__version__, '| CPU threads:', torch.get_num_threads())"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def write(rel, cells):
    only = __import__("os").environ.get("BTL03_ONLY")
    if only and rel not in only.split(";"):
        return
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = NB / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


# ---------------------------------------------------------------- 0. Getting Started
write("0. Getting Started/getting_started.ipynb", [
    md("""# Getting started với PyTorch
Bản gốc in phiên bản TensorFlow và danh sách thiết bị qua `device_lib.list_local_devices()`.
Bản PyTorch in phiên bản thư viện và kiểm tra CPU/GPU qua `torch.cuda`."""),
    code("import torch\nprint(torch.__version__)"),
    code("""print('CUDA khả dụng:', torch.cuda.is_available())
print('Số luồng CPU PyTorch dùng:', torch.get_num_threads())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
else:
    print('Thiết bị: cpu')"""),
])

write("0. Getting Started/Iris_Bayesian_decision_making.ipynb", [
    md("""# Quyết định Bayes trên Iris
Notebook gốc không dùng Keras: tính trung bình và hiệp phương sai của từng lớp rồi phân loại bằng `GaussianNB` của scikit-learn.
Bản này giữ nguyên phần scikit-learn và bổ sung một bộ phân loại Bayes viết bằng tensor PyTorch,
dùng chính các vector trung bình và ma trận hiệp phương sai đã tính để so sánh."""),
    code("""from sklearn import datasets
from sklearn.naive_bayes import GaussianNB
import numpy as np
import torch
import time
np.random.seed(42)"""),
    code("""iris = datasets.load_iris()

# chọn ngẫu nhiên 60% mẫu để huấn luyện, phần còn lại để kiểm thử
train_indx = np.random.choice(range(0, 150), int(iris.target.shape[0]/100*60), replace=False)
test_indx = np.array([indx for indx in np.arange(0, 150, 1) if indx not in train_indx])

x_train = iris.data[train_indx, :]
y_train = iris.target[train_indx]
x_test = iris.data[test_indx, :]
y_test = iris.target[test_indx]
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)"""),
    code("""mus, sigmas = [], []
for k in range(3):
    mus.append(np.mean(x_train[y_train == k], axis=0))
    sigmas.append(np.cov(x_train[y_train == k], rowvar=0))
    print('Lớp', k, '\\nmu =', mus[-1], '\\nsigma =\\n', sigmas[-1])"""),
    code("""gnb = GaussianNB()
y_pred = gnb.fit(x_train, y_train).predict(x_test)
acc_sklearn = (y_test == y_pred).sum()/x_test.shape[0]
print('Testing classification accuracy (GaussianNB): %.4f' % acc_sklearn)"""),
    md("""### Phiên bản PyTorch: chọn lớp có log p(x | lớp) + log P(lớp) lớn nhất
Khác với `GaussianNB` (giả sử các đặc trưng độc lập), bản này dùng đầy đủ ma trận hiệp phương sai."""),
    code("""xt = torch.tensor(x_test, dtype=torch.float64)
priors = torch.tensor([np.mean(y_train == k) for k in range(3)], dtype=torch.float64)
scores = torch.stack([
    torch.distributions.MultivariateNormal(torch.tensor(mus[k]), torch.tensor(sigmas[k])).log_prob(xt) + priors[k].log()
    for k in range(3)], dim=1)
y_pred_torch = scores.argmax(1).numpy()
acc_torch = (y_pred_torch == y_test).mean()
print('Testing classification accuracy (Bayes, PyTorch): %.4f' % acc_torch)"""),
])

write("colab_getting_started.ipynb", [
    md("""# Làm quen Google Colab (bản PyTorch)
Notebook gốc hướng dẫn chọn GPU trên Colab, chạy lệnh Linux, cài thư viện và gắn Google Drive.
Các lệnh chỉ chạy được trên Colab được giữ dưới dạng chú thích; phần kiểm tra phần cứng viết lại bằng PyTorch."""),
    code("""# Trên Colab: Runtime > Change runtime type > GPU
import platform, torch
print('Python', platform.python_version(), '| PyTorch', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'không có, đang dùng CPU')"""),
    code("""# Colab chạy lệnh Linux bắt đầu bằng dấu '!', ví dụ:
# !uname -a
# !pip install torch torchvision
print(platform.platform())"""),
    code("""# Gắn Google Drive (chỉ chạy trên Colab):
# from google.colab import drive
# drive.mount('/content/drive')
# Sau đó đọc ảnh bằng matplotlib/OpenCV và lưu checkpoint PyTorch vào Drive:
# torch.save(model.state_dict(), '/content/drive/My Drive/model.pt')
x = torch.randn(3, 3)
print('Tensor thử nghiệm:', x.shape, x.device)"""),
])

# ---------------------------------------------------------------- 1. MLP
write("1. MLP/Func_apxm_MLP.ipynb", [
    md("""# Xấp xỉ hàm mật độ Gaussian 2 chiều bằng MLP (PyTorch)
Chuyển từ `1. MLP/Func_apxm_MLP.ipynb`. Giữ nguyên dữ liệu lưới 32×32 (huấn luyện) và 10×10 (kiểm thử),
mạng `Dense(B, sigmoid) → Dense(1, sigmoid)`, MSE, SGD lr = 0,01, batch 128 và ba thí nghiệm A, B, C.

| Keras | PyTorch |
|---|---|
| `Input(shape=(2,))` + `Dense(B, activation='sigmoid')` | `nn.Linear(2, B)` + `torch.sigmoid` |
| `Dense(1, activation='sigmoid')` | `nn.Linear(B, 1)` + `torch.sigmoid` |
| `loss='mean_squared_error'`, `SGD(lr=0.01)` | `nn.MSELoss()`, `torch.optim.SGD(lr=0.01)` |
| `model.fit(..., verbose=0)` / `model.evaluate` | `fit(...)` / `evaluate(...)` trong `src/keras_compat.py` |"""),
    code(SETUP),
    code("""from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import multivariate_normal

def gauss_grid(A):
    x1, x2 = np.mgrid[-3.0:3.0:A, -3.0:3.0:A]
    x1x2 = np.column_stack([x1.flat, x2.flat])
    y = multivariate_normal.pdf(x1x2, mean=np.array([0.0, 0.0]), cov=np.diag([1, 1])).reshape(x1.shape)
    return x1, x2, x1x2, y

x1, x2, x_train, y = gauss_grid(32j)
y_train = y.flatten()
fig = plt.figure(); ax = fig.add_subplot(111, projection='3d'); ax.plot_surface(x1, x2, y); plt.title('training data'); plt.show()

x1, x2, x_test, y = gauss_grid(10j)
y_test = y.flatten()
fig = plt.figure(); ax = fig.add_subplot(111, projection='3d'); ax.plot_surface(x1, x2, y); plt.title('testing data'); plt.show()

Xtr = torch.tensor(x_train, dtype=torch.float32); Ytr = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
Xte = torch.tensor(x_test, dtype=torch.float32); Yte = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
print(Xtr.shape, Xte.shape)"""),
    code("""class GaussMLP(nn.Module):
    def __init__(self, B=16):
        super().__init__()
        self.fc = nn.Linear(2, B)
        self.gauss_apxm = nn.Linear(B, 1)
    def forward(self, x):
        return torch.sigmoid(self.gauss_apxm(torch.sigmoid(self.fc(x))))

def gauss_mlp(B=16):
    return keras_init(GaussMLP(B))

summary(gauss_mlp(16), (2,))"""),
    code("""mse = nn.MSELoss()
tot_train = 1001

def train_once(A, B, C, seed):
    model = gauss_mlp(B=B)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sel_indx = np.random.choice(range(1, tot_train), size=A, replace=False)
    fit(model, Xtr[sel_indx], Ytr[sel_indx], mse, opt, epochs=C, batch_size=128,
        validation_data=(Xte, Yte), verbose=False, seed=seed)
    return evaluate(model, Xtr, Ytr, mse)[0], evaluate(model, Xte, Yte, mse)[0]

def plot_curve(xs, tr, te, title, xlabel, fname):
    plt.plot(xs, tr, 'o-', label='training'); plt.plot(xs, te, 's--', label='testing')
    plt.legend(); plt.title(title); plt.xlabel(xlabel); plt.ylabel('Error')
    plt.savefig(FIGS / fname, dpi=150, bbox_inches='tight'); plt.show()"""),
    md("### (4.1) Số mẫu huấn luyện A (B = 16 nút ẩn, C = 100 epoch)"),
    code("""t0 = time.time()
A_array, tr_A, te_A = [], [], []
for A in np.arange(100, tot_train, 100):
    a, b = train_once(A, 16, 100, seed=int(A))
    A_array.append(int(A)); tr_A.append(a); te_A.append(b)
plot_curve(A_array, tr_A, te_A, 'Number of training samples (A)', '#-samples', 'func_apxm_A.png')
for a, b, c in zip(A_array, tr_A, te_A): print(f'A={a:4d}  train MSE={b:.3e}  test MSE={c:.3e}')"""),
    md("### (4.2) Số nút ẩn B (A = 800, C = 100)"),
    code("""B_array, tr_B, te_B = [], [], []
B = 8
while B <= 512:
    a, b = train_once(800, B, 100, seed=B)
    B_array.append(B); tr_B.append(a); te_B.append(b)
    B *= 2
plot_curve(B_array, tr_B, te_B, 'Number of hidden nodes (B)', 'Number of hidden nodes', 'func_apxm_B.png')
for a, b, c in zip(B_array, tr_B, te_B): print(f'B={a:4d}  train MSE={b:.3e}  test MSE={c:.3e}')"""),
    md("### (4.3) Số epoch C (A = 800, B = 128)"),
    code("""C_array, tr_C, te_C = [], [], []
for C in np.arange(10, 200, 10):
    a, b = train_once(800, 128, int(C), seed=int(C))
    C_array.append(int(C)); tr_C.append(a); te_C.append(b)
plot_curve(C_array, tr_C, te_C, 'Number of epochs (C)', 'Epochs', 'func_apxm_C.png')
for a, b, c in zip(C_array, tr_C, te_C): print(f'C={a:4d}  train MSE={b:.3e}  test MSE={c:.3e}')
elapsed = time.time() - t0
print('Tổng thời gian ba thí nghiệm: %.1f giây' % elapsed)"""),
    code("""import csv
with open(LOGS / 'Func_apxm_MLP.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['thi_nghiem', 'gia_tri', 'train_mse', 'test_mse'])
    for name, xs, tr, te in [('A', A_array, tr_A, te_A), ('B', B_array, tr_B, te_B), ('C', C_array, tr_C, te_C)]:
        for a, b, c in zip(xs, tr, te): w.writerow([name, a, b, c])
save_result('Func_apxm_MLP', model='GaussMLP', params_B16=count_params(gauss_mlp(16)),
            runs=len(A_array) + len(B_array) + len(C_array), best_test_mse=min(te_A + te_B + te_C),
            test_mse_A800=te_A[A_array.index(800)], seconds=elapsed,
            epochs_note='Đúng như bản gốc: A 100..1000, B 8..512, C 10..190')"""),
])

MNIST_LOAD = """with np.load(DATA / 'mnist.npz') as f:   # cùng tệp mà keras.datasets.mnist.load_data() tải về
    x_train, y_train = f['x_train'], f['y_train']
    x_test, y_test = f['x_test'], f['y_test']
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255
print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')
# Keras đổi nhãn sang one-hot (to_categorical) cho categorical_crossentropy.
# nn.CrossEntropyLoss nhận trực tiếp chỉ số lớp nên giữ y dạng số nguyên.
Ytr = torch.tensor(y_train, dtype=torch.long); Yte = torch.tensor(y_test, dtype=torch.long)"""

write("1. MLP/MNIST_MLP.ipynb", [
    md("""# MLP nhận dạng chữ số MNIST (PyTorch)
Chuyển từ `1. MLP/MNIST_MLP.ipynb`. Giữ nguyên toàn bộ 60.000/10.000 ảnh, kiến trúc
`Flatten → Dense(512, relu) → Dropout(0,2) → Dense(512, relu) → Dropout(0,2) → Dense(10, softmax)`,
SGD lr = 0,01, batch 128, 30 epoch.

| Keras | PyTorch |
|---|---|
| `Dense(10, activation='softmax')` + `categorical_crossentropy` | `nn.Linear(512, 10)` trả logits + `nn.CrossEntropyLoss()` (gộp log-softmax và NLL) |
| `keras.utils.to_categorical(y, 10)` | giữ nhãn số nguyên `torch.long` |
| `model.predict(x)` trả xác suất | `torch.softmax(model(x), 1)` |
| `Model(inputs, [fc2.output, model.output])` | `forward` trả thêm đặc trưng tầng `fc2` |"""),
    code(SETUP),
    code("num_classes = 10   # 10 classes: 0, 1,..., 9"),
    md("# (1) Data"),
    code(MNIST_LOAD + "\nXtr = torch.tensor(x_train); Xte = torch.tensor(x_test)"),
    md("# (2) Declare model"),
    code("""class MNIST_MLP(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 512); self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 512); self.dropout2 = nn.Dropout(0.2)
        self.fc3_10ways_softmax = nn.Linear(512, num_classes)
    def features(self, x):          # đầu ra tầng fc2 (sau ReLU), giống model.get_layer('fc2').output
        x = self.dropout1(torch.relu(self.fc1(self.flatten(x))))
        return torch.relu(self.fc2(x))
    def forward(self, x):
        return self.fc3_10ways_softmax(self.dropout2(self.features(x)))   # logits

model = keras_init(MNIST_MLP(num_classes))
summary(model, (28, 28))"""),
    md("# (3) Train defined model"),
    code("""loss = nn.CrossEntropyLoss()
lr = 0.01
optimizer = torch.optim.SGD(model.parameters(), lr=lr)
batch_size = 128
epochs = 30

starting_time = time.time()
history = fit(model, Xtr, Ytr, loss, optimizer, epochs, batch_size,
              validation_data=(Xte, Yte), metric_fn=accuracy_onehot, log_name='MNIST_MLP')
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))"""),
    md("# (4) Evaluate trained model"),
    code("""score = evaluate(model, Xte, Yte, loss, accuracy_onehot)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code("""plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1); plt.plot(history['loss'], label='train'); plt.plot(history['val_loss'], label='test'); plt.title('loss'); plt.legend()
plt.subplot(1, 2, 2); plt.plot(history['acc'], label='train'); plt.plot(history['val_acc'], label='test'); plt.title('accuracy'); plt.legend()
plt.savefig(FIGS / 'MNIST_MLP_curves.png', dpi=150, bbox_inches='tight'); plt.show()"""),
    code("""random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
test_label = y_test[random_test_index]
y_pred = torch.softmax(predict(model, torch.tensor(test_img).unsqueeze(0)), 1).numpy()
pred_label = np.argmax(y_pred)
plt.imshow(test_img, cmap='gray')
plt.title('true label = %d, predicted label = %d' % (test_label, pred_label)); plt.show()
print('y_pred.shape =', y_pred.shape, '| tổng xác suất =', y_pred.sum(axis=1))"""),
    md("### Lấy đồng thời đặc trưng tầng fc2 và đầu ra (tương đương `Model(inputs, [fc2.output, model.output])`)"),
    code("""model.eval()
with torch.no_grad():
    xb = torch.tensor(test_img).unsqueeze(0)
    y_feat = model.features(xb)
    y_out = torch.softmax(model(xb), 1)
print(y_feat.shape, y_out.shape)
print(y_feat[0, :20])"""),
    code("""save_result('MNIST_MLP', model='MNIST_MLP', params=count_params(model), epochs=len(history['loss']),
            epochs_keras=30, train_size=len(Xtr), test_size=len(Xte), test_loss=score[0], test_acc=score[1],
            keras_reference_acc=0.9648, seconds=history['total_seconds'])"""),
])

write("2. CNN + MLP/1_MNIST_CNN.ipynb", [
    md("""# CNN + MLP nhận dạng chữ số MNIST (PyTorch)
Chuyển từ `2. CNN + MLP/1_MNIST_CNN.ipynb`: ba khối `Conv2D(3×3, same) → MaxPool(2) → Dropout(0,2)` với 64/128/256 bộ lọc,
sau đó `Dense(512) → Dense(512) → Dense(10)`. SGD lr = 0,01, batch 128, dùng đủ 60.000/10.000 ảnh.

**Ngân sách:** bản gốc 30 epoch trên GPU. Máy của em chỉ có CPU nên chạy `EPOCHS` epoch (ghi ở ô cấu hình); các siêu tham số khác giữ nguyên.

| Keras (NHWC) | PyTorch (NCHW) |
|---|---|
| `Input(shape=(28, 28, 1))` | tensor `(N, 1, 28, 28)` |
| `Conv2D(64, (3,3), padding='same', activation='relu')` | `nn.Conv2d(1, 64, 3, padding=1)` + `ReLU` |
| `Dropout(0.2)` sau pooling | `nn.Dropout(0.2)` (tắt từng phần tử như Keras, không phải `Dropout2d`) |
| `Flatten` trên `(3, 3, 256)` | `nn.Flatten` trên `(256, 3, 3)`; thứ tự phần tử khác nhưng số chiều 2.304 giống nhau |
| `GlobalAveragePooling2D()(pool3)` | `feat.mean(dim=(2, 3))` |"""),
    code(SETUP),
    code("""num_classes = 10
EPOCHS = int(os.environ.get('BTL03_MNIST_CNN_EPOCHS', '15'))   # bản gốc: 30
print('Số epoch chạy:', EPOCHS)"""),
    md("# (1) Data"),
    code(MNIST_LOAD + "\nXtr = torch.tensor(x_train).unsqueeze(1); Xte = torch.tensor(x_test).unsqueeze(1)\nprint(Xtr.shape)"),
    md("# (2) Declare model"),
    code("""class MNIST_CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2))
        self.conv1, self.conv2, self.conv3 = block(1, 64), block(64, 128), block(128, 256)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256 * 3 * 3, 512); self.fc_dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 512); self.fc_dropout2 = nn.Dropout(0.2)
        self.fc3_10ways_softmax = nn.Linear(512, num_classes)
    def pool3(self, x):
        return self.conv3(self.conv2(self.conv1(x)))
    def fc2_features(self, x):
        x = self.fc_dropout1(torch.relu(self.fc1(self.flatten(self.pool3(x)))))
        return torch.relu(self.fc2(x))
    def forward(self, x):
        return self.fc3_10ways_softmax(self.fc_dropout2(self.fc2_features(x)))

model = keras_init(MNIST_CNN(num_classes))
summary(model, (1, 28, 28))"""),
    md("# (3) Train defined model"),
    code("""loss = nn.CrossEntropyLoss()
lr = 0.01
optimizer = torch.optim.SGD(model.parameters(), lr=lr)
batch_size = 128

starting_time = time.time()
history = fit(model, Xtr, Ytr, loss, optimizer, EPOCHS, batch_size,
              validation_data=(Xte, Yte), metric_fn=accuracy_onehot, log_name='MNIST_CNN')
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))
torch.save(model.state_dict(), CKPT / 'MNIST_CNN.pt')"""),
    md("# (4) Evaluate trained model"),
    code("""score = evaluate(model, Xte, Yte, loss, accuracy_onehot)
print('Test loss:', score[0])
print('Test accuracy:', score[1])
plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1); plt.plot(history['loss'], label='train'); plt.plot(history['val_loss'], label='test'); plt.title('loss'); plt.legend()
plt.subplot(1, 2, 2); plt.plot(history['acc'], label='train'); plt.plot(history['val_acc'], label='test'); plt.title('accuracy'); plt.legend()
plt.savefig(FIGS / 'MNIST_CNN_curves.png', dpi=150, bbox_inches='tight'); plt.show()"""),
    code("""random_test_index = np.random.choice(x_test.shape[0], size=1)[0]
test_img = x_test[random_test_index]
pred_label = predict(model, torch.tensor(test_img).view(1, 1, 28, 28)).argmax(1).item()
plt.imshow(test_img, cmap='gray')
plt.title('true label = %d, predicted label = %d' % (y_test[random_test_index], pred_label)); plt.show()"""),
    md("### Trực quan hóa bằng PCA: ảnh gốc, đặc trưng fc2 và GlobalAveragePooling của pool3"),
    code("""from sklearn.decomposition import PCA
import seaborn as sns

def pca_plot(data, title, fname):
    pc = PCA(n_components=2).fit_transform(data)
    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=pc[:, 0], y=pc[:, 1], hue=y_train, palette='viridis', s=4, linewidth=0)
    plt.xlabel('PC1'); plt.ylabel('PC2'); plt.title(title, {'fontsize': 14})
    plt.savefig(FIGS / fname, dpi=120, bbox_inches='tight'); plt.show()

data_org = x_train.reshape(x_train.shape[0], -1)
pca_plot(data_org, 'PCA của ảnh MNIST gốc (784 chiều)', 'MNIST_CNN_pca_raw.png')

model.eval()
with torch.no_grad():
    y_feat = torch.cat([model.fc2_features(Xtr[i:i+1000]) for i in range(0, len(Xtr), 1000)]).numpy()
    y2_feat = torch.cat([model.pool3(Xtr[i:i+1000]).mean(dim=(2, 3)) for i in range(0, len(Xtr), 1000)]).numpy()
print(y_feat.shape, y2_feat.shape)
pca_plot(y_feat, 'PCA của đặc trưng fc2 (512 chiều)', 'MNIST_CNN_pca_fc2.png')
pca_plot(y2_feat, 'PCA của GlobalAveragePooling(pool3) (256 chiều)', 'MNIST_CNN_pca_gap.png')"""),
    code("""save_result('MNIST_CNN', model='MNIST_CNN', params=count_params(model), epochs=len(history['loss']),
            epochs_keras=30, train_size=len(Xtr), test_size=len(Xte), test_loss=score[0], test_acc=score[1],
            keras_reference_acc=0.9884, seconds=history['total_seconds'])"""),
])

# ---------------------------------------------------------------- Gender (2 bản)
GENDER_MODEL = """class Gender_CNN(nn.Module):
    \"\"\"5 khối tích chập 16-32-64-128-256 (padding same) + Dense 1024-1024-2, đúng như bản Keras.\"\"\"
    def __init__(self, num_classes=2):
        super().__init__()
        cfg = [(1, 16, 2), (16, 32, 3), (32, 64, 3), (64, 128, 3), (128, 256, 3)]
        blocks = []
        for cin, cout, n in cfg:
            layers = []
            for i in range(n):
                layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1), nn.ReLU()]
            layers += [nn.MaxPool2d(2), nn.Dropout(0.2)]
            blocks.append(nn.Sequential(*layers))
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 2 * 2, 1024), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.2), nn.Linear(1024, num_classes))
    def forward(self, x):
        return self.classifier(self.features(x))

model = keras_init(Gender_CNN(num_classes))
summary(model, (1, 64, 64))
assert count_params(model) == 4_063_570, 'Số tham số phải khớp model.summary() của Keras (4.063.570)'
print('Số tham số khớp bản Keras: 4.063.570')"""

GENDER_DATA = """# Tải dữ liệu tại link Google Drive giảng viên ghi trong notebook gốc:
# https://drive.google.com/drive/folders/0BxINLo5jshCRYW8xODhNSlkyLTQ
# và đặt 4 tệp .npy vào thư mục data/gender/
GENDER = DATA / 'gender'
files = ['64_64_11938_4098_train_x_onehot.npy', '64_64_11938_4098_train_y_onehot.npy',
         '64_64_5968_4098_val_x_onehot.npy', '64_64_5968_4098_val_y_onehot.npy']
HAS_DATA = all((GENDER / f).exists() for f in files)
if HAS_DATA:
    x_train = np.rot90(np.load(GENDER / files[0]), k=3, axes=(1, 2))
    y_train = np.load(GENDER / files[1])
    x_test = np.rot90(np.load(GENDER / files[2]), k=3, axes=(1, 2))
    y_test = np.load(GENDER / files[3])
    # NHWC -> NCHW, one-hot -> chỉ số lớp
    Xtr = torch.tensor(np.ascontiguousarray(x_train.transpose(0, 3, 1, 2)), dtype=torch.float32)
    Xte = torch.tensor(np.ascontiguousarray(x_test.transpose(0, 3, 1, 2)), dtype=torch.float32)
    Ytr = torch.tensor(y_train.argmax(1)); Yte = torch.tensor(y_test.argmax(1))
    print('Train:', Xtr.shape, '| Test:', Xte.shape)
else:
    print('Không tìm thấy 4 tệp .npy của bộ WIKI trong', GENDER)
    print('Gói examples.zip không kèm dữ liệu này và thư mục Google Drive trả lỗi 401 khi tải tự động.')
    print('Notebook chỉ kiểm tra kiến trúc; em không thay bằng dữ liệu giả.')"""

write("2. CNN + MLP/2_Human_Gender_CNN.ipynb", [
    md("""# CNN + MLP phân loại giới tính trên WIKI 64×64 (PyTorch)
Chuyển từ `2. CNN + MLP/2_Human_Gender_CNN.ipynb`. Kiến trúc 5 khối tích chập (13 lớp Conv2D) + 2 lớp Dense 1.024, Adam lr = 0,0001, batch 128.

**Dữ liệu:** 4 tệp `.npy` của bộ WIKI (11.938 ảnh train, 5.968 ảnh test) tải từ thư mục Google Drive ghi trong notebook gốc, đặt trong `data/gender/`.

**Ngân sách:** bản gốc chạy 30 epoch trên GPU; trên CPU em chạy `EPOCHS` epoch (biến môi trường `BTL03_GENDER_EPOCHS`)."""),
    code(SETUP),
    code("num_classes = 2   # male vs. female"),
    md("# (1) Data"),
    code(GENDER_DATA),
    md("# (2) Declare model"),
    code(GENDER_MODEL),
    code("""# Kiểm tra lượt suy luận trên một batch ảnh 0 (chỉ để kiểm tra kích thước tensor)
with torch.no_grad():
    out = model.eval()(torch.zeros(4, 1, 64, 64))
print('Đầu ra:', tuple(out.shape), '-> 2 logit cho female/male')"""),
    md("# (3) Train defined model"),
    code("""loss = nn.CrossEntropyLoss()
lr = 0.0001
optimizer = keras_adam(model.parameters(), lr)
batch_size = 128
epochs = int(os.environ.get('BTL03_GENDER_EPOCHS', '10'))   # bản gốc: 30
if HAS_DATA:
    starting_time = time.time()
    history = fit(model, Xtr, Ytr, loss, optimizer, epochs, batch_size,
                  validation_data=(Xte, Yte), metric_fn=accuracy_onehot, log_name='Gender_CNN')
    print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))
else:
    print('Bỏ qua huấn luyện vì thiếu dữ liệu WIKI.')"""),
    md("# (4) Evaluate trained model"),
    code("""def int2gender(num):
    return 'female' if num == 0 else 'male'

if HAS_DATA:
    score = evaluate(model, Xte, Yte, loss, accuracy_onehot)
    print('Test loss:', score[0]); print('Test accuracy:', score[1])
    i = np.random.choice(len(Xte))
    pred = predict(model, Xte[i:i+1]).argmax(1).item()
    plt.imshow(Xte[i, 0], cmap='gray')
    plt.title('true label = %s, predicted label = %s' % (int2gender(Yte[i].item()), int2gender(pred))); plt.show()
    from sklearn.metrics import f1_score
    pred_all = predict(model, Xte).argmax(1).numpy()
    macro_f1 = f1_score(Yte.numpy(), pred_all, average='macro')
    majority = float(np.bincount(Yte.numpy()).max() / len(Yte))
    print('Macro-F1: %.4f | Tỷ lệ lớp đông nhất: %.4f | Số lớp được dự đoán: %d' % (macro_f1, majority, len(np.unique(pred_all))))
    save_result('2_Human_Gender_CNN', model='Gender_CNN', params=count_params(model), keras_params=4063570,
                data_available=True, epochs=len(history['loss']), epochs_keras=30, train_size=len(Xtr), test_size=len(Xte),
                test_loss=score[0], test_acc=score[1], macro_f1=macro_f1, majority=majority,
                keras_reference_acc=0.8264, seconds=history['total_seconds'])
else:
    save_result('2_Human_Gender_CNN', model='Gender_CNN', params=count_params(model), keras_params=4063570,
                data_available=False, keras_reference_acc=0.8264, note='Thiếu dữ liệu WIKI')"""),
])

write("4. Training Utilities/2_Human_Gender_CNN.ipynb", [
    md("""# Training utilities: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard (PyTorch)
Chuyển từ `4. Training Utilities/2_Human_Gender_CNN.ipynb`.

| Keras callback | PyTorch trong bài |
|---|---|
| `ModelCheckpoint(monitor='val_loss', save_best_only=True, filepath=...)` | lớp `ModelCheckpoint` lưu `state_dict()` khi `val_loss` giảm |
| `EarlyStopping(monitor='val_loss', patience=5)` | lớp `EarlyStopping`, dừng vòng lặp epoch |
| `ReduceLROnPlateau(factor=0.1, patience=5, min_lr=1e-4)` | `torch.optim.lr_scheduler.ReduceLROnPlateau` cùng tham số |
| `TensorBoard(log_dir='./logs')` | `CSVLogger` ghi từng epoch ra `logs/*.csv` rồi vẽ bằng matplotlib (máy không cài `tensorboard`; có thể thay bằng `torch.utils.tensorboard.SummaryWriter`) |
| `model.load_weights('...hdf5')` | `model.load_state_dict(torch.load('...pt'))` |

**Dữ liệu:** giống notebook Gender ở mục 2 (bộ WIKI, `data/gender/`).

**Ngân sách:** bản gốc đặt 100.000 epoch và để EarlyStopping dừng (dừng ở epoch 32 trên GPU). Trên CPU em đặt tối đa `MAX_EPOCHS`
epoch (biến môi trường `BTL03_GENDER_CB_EPOCHS`); EarlyStopping vẫn có thể dừng sớm hơn."""),
    code(SETUP),
    code("num_classes = 2"),
    md("# (1) Data"),
    code(GENDER_DATA),
    md("# (2) Declare model"),
    code(GENDER_MODEL),
    md("# (3) Train defined model"),
    code("""loss = nn.CrossEntropyLoss()
lr = 0.001
optimizer = keras_adam(model.parameters(), lr)
batch_size = 128
epochs = int(os.environ.get('BTL03_GENDER_CB_EPOCHS', '100000'))   # bản gốc: 100000, dừng bằng EarlyStopping

# ===============================
#      Training utilities
# ===============================
check_pointer = ModelCheckpoint(CKPT / 'gender_{epoch:06d}-{loss:.4f}-{acc:.4f}-{val_loss:.4f}-{val_acc:.4f}.pt')
early_stopping = EarlyStopping(patience=5)
reduce_lr = ReduceLROnPlateau(optimizer, factor=0.1, patience=5, min_lr=0.0001)
callbacks = [check_pointer, early_stopping, reduce_lr]   # CSVLogger được bật qua log_name

if HAS_DATA:
    starting_time = time.time()
    history = fit(model, Xtr, Ytr, loss, optimizer, epochs, batch_size, validation_data=(Xte, Yte),
                  metric_fn=accuracy_onehot, callbacks=callbacks, log_name='Gender_CNN_callbacks')
    print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))
else:
    print('Bỏ qua huấn luyện vì thiếu dữ liệu WIKI.')"""),
    md("### Nạp lại checkpoint tốt nhất và đánh giá lại (tương đương `model.load_weights`)"),
    code("""if HAS_DATA and check_pointer.best_path is not None:
    model.load_state_dict(torch.load(check_pointer.best_path))
    score = evaluate(model, Xte, Yte, loss, accuracy_onehot)
    print(check_pointer.best_path.name, score)"""),
    md("### Thay cho TensorBoard: vẽ đường học từ tệp CSV"),
    code("""import pandas as pd
log = LOGS / 'Gender_CNN_callbacks.csv'
if HAS_DATA and log.exists():
    df = pd.read_csv(log)
    df.plot(x='epoch', y=['loss', 'val_loss']); df.plot(x='epoch', y=['acc', 'val_acc']); plt.show()
else:
    print('Chưa có log huấn luyện vì thiếu dữ liệu.')
if HAS_DATA:
    from sklearn.metrics import f1_score
    pred_all = predict(model, Xte).argmax(1).numpy()
    macro_f1 = f1_score(Yte.numpy(), pred_all, average='macro')
    best_epoch = int(np.argmin(history['val_loss'])) + 1
    print('Checkpoint tốt nhất: epoch %d | Macro-F1: %.4f' % (best_epoch, macro_f1))
    save_result('4_Human_Gender_CNN_callbacks', model='Gender_CNN', params=count_params(model), keras_params=4063570,
                data_available=True, epochs=len(history['loss']), best_epoch=best_epoch, epochs_keras='100000 (EarlyStopping dừng ở 32)',
                train_size=len(Xtr), test_size=len(Xte), test_loss=score[0], test_acc=score[1], macro_f1=macro_f1,
                early_stopped=early_stopping.stopped_epoch, final_lr=history['lr'][-1],
                keras_reference_acc=0.8773, seconds=history['total_seconds'])
else:
    save_result('4_Human_Gender_CNN_callbacks', model='Gender_CNN', params=count_params(model), keras_params=4063570,
                data_available=False, keras_reference_acc=0.8773, note='Thiếu dữ liệu WIKI')"""),
])

# ---------------------------------------------------------------- Emotion (2 bản)
FER_LOAD = """import pandas as pd, zipfile
# fer2013_training_onehot.csv và fer2013_publictest_onehot.csv của giảng viên được tạo từ fer2013.csv
# (cột Usage = Training / PublicTest). Em đọc trực tiếp fer2013.csv, cho cùng 28.709 / 3.589 ảnh.
with zipfile.ZipFile(DATA / 'fer2013.zip') as z, z.open('fer2013.csv') as f:
    df = pd.read_csv(f)

def to_xy(part):
    sub = df[df['Usage'] == part]
    x = np.stack([np.array(p.split(), dtype=np.float32) for p in sub['pixels']]).reshape(-1, 1, 48, 48)
    return torch.tensor(x), torch.tensor(sub['emotion'].values, dtype=torch.long)

# Bản Keras đưa thẳng giá trị pixel 0..255 vào mạng (không chia 255); bản PyTorch giữ nguyên điều này.
x_training, y_training = to_xy('Training')
x_testing, y_testing = to_xy('PublicTest')
print('Training:', tuple(x_training.shape), '| PublicTest:', tuple(x_testing.shape))"""

EMO_MODEL = """class Emotion_CNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),      # conv1_1, same
            nn.Conv2d(64, 64, 3), nn.ReLU(),                 # conv1_2, valid: 48 -> 46
            nn.MaxPool2d(2), nn.Dropout(0.25))               # 46 -> 23
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),     # conv2_1, same
            nn.Conv2d(128, 128, 3), nn.ReLU(),               # conv2_2, valid: 23 -> 21
            nn.Conv2d(128, 218, 3, padding=1), nn.ReLU(),    # conv2_3, same
            nn.Conv2d(218, 218, 3), nn.ReLU(),               # conv2_4, valid: 21 -> 19
            nn.MaxPool2d(2), nn.Dropout(0.25))               # 19 -> 9
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(218 * 9 * 9, 1024), nn.ReLU(), nn.Dropout(0.5),
                                  nn.Linear(1024, num_classes))
    def forward(self, x):
        return self.head(self.block2(self.block1(x)))

model = keras_init(Emotion_CNN(num_classes))
summary(model, (1, 48, 48))
assert count_params(model) == 19_028_287, 'Số tham số phải khớp Keras (19.028.287)'"""

EMO_EVAL = """def get_emotion(idx):
    return ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'][int(idx)]

img_indx = np.uint32(np.random.rand() * (len(x_testing) - 1))
sample = x_testing[img_indx:img_indx + 1]
pred_cls = predict(model, sample).argmax(1).item()
plt.imshow(sample[0, 0], cmap='gray'); plt.show()
print('> testing image index: %d\\n> true emotion: %s\\n> predicted emotion: %s'
      % (img_indx, get_emotion(y_testing[img_indx]), get_emotion(pred_cls)))

from sklearn.metrics import confusion_matrix, f1_score
pred_all = predict(model, x_testing).argmax(1).numpy()
cm = confusion_matrix(y_testing.numpy(), pred_all)
macro_f1 = f1_score(y_testing.numpy(), pred_all, average='macro')
plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap='Blues')
labels = [get_emotion(i) for i in range(7)]
plt.xticks(range(7), labels, rotation=45); plt.yticks(range(7), labels)
for i in range(7):
    for j in range(7):
        plt.text(j, i, cm[i, j], ha='center', va='center', fontsize=8)
plt.xlabel('Dự đoán'); plt.ylabel('Nhãn thật'); plt.title('Ma trận nhầm lẫn trên PublicTest')"""

write("2. CNN + MLP/3_Emotion_Reg_CNN.ipynb", [
    md("""# CNN nhận diện biểu cảm khuôn mặt FER2013 (PyTorch)
Chuyển từ `2. CNN + MLP/3_Emotion_Reg_CNN.ipynb`: 6 lớp Conv2D (64-64-128-128-218-218, xen kẽ `same`/`valid`),
`Dense(1024) → Dropout(0,5) → Dense(7)`, Adam lr = 0,0001, batch 128. Bản gốc huấn luyện 15 epoch trên GPU GTX 1080 (6,1 phút);
giảng viên ghi chú Core i7 mất khoảng 302,6 phút.

**Ngân sách:** mạng có 19.028.287 tham số; trên CPU của em mỗi epoch mất khoảng 9–15 phút,
nên notebook chạy `EPOCHS` epoch trên đủ 28.709 ảnh Training và đánh giá trên đủ 3.589 ảnh PublicTest.

| Keras | PyTorch |
|---|---|
| `padding='valid'` | `nn.Conv2d(..., padding=0)` (mặc định) |
| `padding='same'` với kernel 3 | `padding=1` |
| `np.expand_dims(x, axis=4)` → `(N, 48, 48, 1)` | `reshape(-1, 1, 48, 48)` |
| nhãn one-hot trong CSV | nhãn số nguyên từ cột `emotion` |"""),
    code(SETUP),
    code("""num_classes = 7   # angry, disgust, fear, happy, sad, surprise, neutral
EPOCHS = int(os.environ.get('BTL03_EMOTION_EPOCHS', '4'))   # bản gốc: 15
print('Số epoch chạy:', EPOCHS)"""),
    md("# (1) Data"),
    code(FER_LOAD),
    md("# (2) Declare model"),
    code(EMO_MODEL),
    md("# (3) Train defined model"),
    code("""loss = nn.CrossEntropyLoss()
lr = 0.0001
optimizer = keras_adam(model.parameters(), lr)
batch_size = 128

starting_time = time.time()
history = fit(model, x_training, y_training, loss, optimizer, EPOCHS, batch_size,
              validation_data=(x_testing, y_testing), metric_fn=accuracy_onehot, log_name='Emotion_CNN')
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))
torch.save(model.state_dict(), CKPT / 'Emotion_CNN.pt')"""),
    md("# (4) Evaluate trained model"),
    code("""score = evaluate(model, x_testing, y_testing, loss, accuracy_onehot)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(EMO_EVAL + """
plt.savefig(FIGS / 'Emotion_CNN_confusion.png', dpi=150, bbox_inches='tight'); plt.show()
print('Macro-F1:', macro_f1)
save_result('3_Emotion_Reg_CNN', model='Emotion_CNN', params=count_params(model), epochs=len(history['loss']),
            epochs_keras=15, train_size=len(x_training), test_size=len(x_testing), test_loss=score[0],
            test_acc=score[1], macro_f1=macro_f1, keras_reference_acc=0.5954, seconds=history['total_seconds'],
            seconds_per_epoch=float(np.mean(history['seconds'])))"""),
])

write("4. Training Utilities/3_Emotion_Reg_CNN.ipynb", [
    md("""# Tăng cường dữ liệu + EarlyStopping cho FER2013 (PyTorch)
Chuyển từ `4. Training Utilities/3_Emotion_Reg_CNN.ipynb`. Cùng mạng 19.028.287 tham số như notebook ở mục 2,
thêm `ImageDataGenerator(rotation_range=45, width_shift_range=0.2, height_shift_range=0.2, horizontal_flip=True)`
và `EarlyStopping(monitor='val_loss', patience=5)`. Bản gốc chạy tối đa 100 epoch, dừng ở epoch 57 trên GPU (22,7 phút).

| Keras | PyTorch |
|---|---|
| `ImageDataGenerator(...).flow(x, y, batch_size=128)` | hàm `augment` áp `RandomAffine(degrees=45, translate=(0.2, 0.2))` và `RandomHorizontalFlip()` cho **từng ảnh** trong batch |
| `fill_mode='nearest'` (mặc định Keras) | `RandomAffine` không có chế độ nearest-fill; vùng trống được tô bằng giá trị biên gần nhất bằng cách đệm lặp giá trị biên (replicate) trước khi xoay |
| `fit_generator(..., steps_per_epoch=len(x)/128)` | `fit(..., augment=augment, steps_per_epoch=225)` |
| `EarlyStopping(patience=5)` | lớp `EarlyStopping(patience=5)` |

**Ngân sách:** trên CPU chỉ chạy được `EPOCHS` epoch trước hạn nộp, nên EarlyStopping chưa có dịp kích hoạt; cơ chế vẫn được giữ trong vòng lặp."""),
    code(SETUP),
    code("""num_classes = 7
EPOCHS = int(os.environ.get('BTL03_EMOTION_AUG_EPOCHS', '3'))   # bản gốc: tối đa 100, dừng ở 57
print('Số epoch tối đa chạy:', EPOCHS)"""),
    md("# (1) Data"),
    code(FER_LOAD),
    md("# (2) Declare model"),
    code(EMO_MODEL),
    md("# (3) Train defined model"),
    code("""import torchvision.transforms.v2 as T
import torch.nn.functional as F

affine = T.Compose([T.RandomAffine(degrees=45, translate=(0.2, 0.2)), T.RandomHorizontalFlip()])

def augment(xb):
    # Đệm 12 pixel bằng giá trị biên (replicate) rồi biến đổi và cắt lại 48x48: vùng lộ ra mang giá trị ảnh lân cận,
    # gần với fill_mode='nearest' của Keras hơn là tô số 0.
    xp = F.pad(xb, (12, 12, 12, 12), mode='replicate')
    out = torch.stack([affine(img) for img in xp])
    return out[:, :, 12:60, 12:60]

plt.figure(figsize=(10, 2.5))
demo = augment(x_training[:6])
for i in range(6):
    plt.subplot(1, 6, i + 1); plt.imshow(demo[i, 0], cmap='gray'); plt.axis('off')
plt.suptitle('Ảnh Training sau tăng cường'); plt.savefig(FIGS / 'Emotion_aug_samples.png', dpi=120, bbox_inches='tight'); plt.show()"""),
    code("""loss = nn.CrossEntropyLoss()
lr = 0.0001
optimizer = keras_adam(model.parameters(), lr)
early_stopping = EarlyStopping(patience=5)
batch_size = 128
steps_per_epoch = int(np.ceil(len(x_training) / batch_size))   # Keras: len(x)/128 = 224,3 -> 225 bước

starting_time = time.time()
history = fit(model, x_training, y_training, loss, optimizer, EPOCHS, batch_size,
              validation_data=(x_testing, y_testing), metric_fn=accuracy_onehot, callbacks=[early_stopping],
              augment=augment, steps_per_epoch=steps_per_epoch, log_name='Emotion_CNN_augment')
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))"""),
    md("# (4) Evaluate trained model"),
    code("""score = evaluate(model, x_testing, y_testing, loss, accuracy_onehot)
print('Test loss:', score[0])
print('Test accuracy:', score[1])"""),
    code(EMO_EVAL + """
plt.savefig(FIGS / 'Emotion_CNN_augment_confusion.png', dpi=150, bbox_inches='tight'); plt.show()
print('Macro-F1:', macro_f1)
save_result('4_Emotion_Reg_CNN_augment', model='Emotion_CNN + augmentation', params=count_params(model),
            epochs=len(history['loss']), epochs_keras='100 (EarlyStopping dừng ở 57)', train_size=len(x_training),
            test_size=len(x_testing), test_loss=score[0], test_acc=score[1], macro_f1=macro_f1,
            keras_reference_acc=0.6163, seconds=history['total_seconds'],
            seconds_per_epoch=float(np.mean(history['seconds'])), early_stopped=early_stopping.stopped_epoch)"""),
])

# ---------------------------------------------------------------- 3. CNN + LSTM
write("3. CNN + LSTM/MNIST_CNN_LSTM.ipynb", [
    md("""# CNN + LSTM ước lượng tổng của một dãy chữ số MNIST (PyTorch)
Chuyển từ `3. CNN + LSTM/MNIST_CNN_LSTM.ipynb`. Mỗi mẫu là dãy tối đa `maxToAdd = 8` ảnh 28×28 (phần thiếu là ảnh 0),
nhãn là tổng các chữ số. Mạng: 3 khối `TimeDistributed(Conv2D → MaxPool → Dropout)` 64/128/256 bộ lọc,
`LSTM(128, return_sequences=True) → LSTM(128) → Dropout(0,22) → Dense(1)`, MAE, SGD lr = 0,01, batch 128.

| Keras | PyTorch |
|---|---|
| `Input(shape=(8, 28, 28, 1))` | tensor `(B, 8, 1, 28, 28)` |
| `TimeDistributed(Conv2D(...))` | gộp trục thời gian vào batch: `x.reshape(B*T, 1, 28, 28)` → CNN → `.view(B, T, -1)` |
| `LSTM(128, return_sequences=True)` | `nn.LSTM(2304, 128, batch_first=True)`, lấy toàn bộ chuỗi đầu ra |
| `LSTM(128, return_sequences=False)` | lấy trạng thái ẩn cuối `h_n[-1]` |
| một vector bias cho mỗi cổng | PyTorch có `bias_ih` và `bias_hh`; em cố định `bias_hh = 0` để số tham số huấn luyện bằng Keras (1.747.073) |
| `loss='mean_absolute_error'` | `nn.L1Loss()` |

**Ngân sách:** bản gốc tạo 60.000 dãy huấn luyện / 10.000 dãy kiểm thử và chạy 30 epoch (GPU 26,6 phút; Core i7 khoảng 13,5 giờ).
Trên CPU, em giữ nguyên `maxToAdd = 8`, quy tắc sinh dãy và seed 2018, nhưng sinh `N_TRAIN` / `N_TEST` dãy và chạy `EPOCHS` epoch."""),
    code(SETUP),
    code("""N_TRAIN = int(os.environ.get('BTL03_LSTM_NTRAIN', '12000'))   # bản gốc: 60000
N_TEST = int(os.environ.get('BTL03_LSTM_NTEST', '2000'))       # bản gốc: 10000
EPOCHS = int(os.environ.get('BTL03_LSTM_EPOCHS', '10'))        # bản gốc: 30
print(N_TRAIN, N_TEST, EPOCHS)"""),
    md("# (1) Data"),
    code("""with np.load(DATA / 'mnist.npz') as f:
    X_train_raw, y_train_temp = f['x_train'].astype('float32') / 255, f['y_train']
    X_test_raw, y_test_temp = f['x_test'].astype('float32') / 255, f['y_test']
print('X_train_raw shape:', X_train_raw.shape)

np.random.seed(2018)
maxToAdd = 8
size = 28

def make_sequences(X_raw, y_raw, n):
    x = np.zeros((n, maxToAdd, 1, size, size), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    for i in range(n):
        numToAdd = int(np.ceil(np.random.rand() * maxToAdd))       # số ảnh trong dãy: 1..8
        indices = np.random.choice(X_raw.shape[0], size=numToAdd)  # chọn ngẫu nhiên có lặp, như bản gốc
        x[i, 0:numToAdd, 0] = X_raw[indices]
        y[i] = np.sum(y_raw[indices])
    return torch.tensor(x), torch.tensor(y).unsqueeze(1)

x_train, y_train = make_sequences(X_train_raw, y_train_temp, N_TRAIN)
x_test, y_test = make_sequences(X_test_raw, y_test_temp, N_TEST)
print('x_train shape:', tuple(x_train.shape), '| x_test shape:', tuple(x_test.shape))"""),
    md("# (2) Declare model"),
    code("""class MNIST_CNN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.2))
        self.cnn = nn.Sequential(block(1, 64), block(64, 128), block(128, 256), nn.Flatten())
        self.lstm1 = nn.LSTM(256 * 3 * 3, 128, batch_first=True)
        self.lstm2 = nn.LSTM(128, 128, batch_first=True)
        self.lstm_dropout = nn.Dropout(0.22)
        self.fc = nn.Linear(128, 1)
    def forward(self, x):
        B, T = x.shape[:2]
        feats = self.cnn(x.reshape(B * T, *x.shape[2:])).view(B, T, -1)   # TimeDistributed
        seq, _ = self.lstm1(feats)                                         # return_sequences=True
        _, (h, _) = self.lstm2(seq)                                        # return_sequences=False
        return self.fc(self.lstm_dropout(h[-1]))

model = keras_init(MNIST_CNN_LSTM())
summary(model, (maxToAdd, 1, 28, 28))
print('Tham số huấn luyện được:', count_params(model), '| Keras: 1.747.073')"""),
    md("# (3) Train defined model"),
    code("""loss = nn.L1Loss()
lr = 0.01
optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr)
batch_size = 128

starting_time = time.time()
history = fit(model, x_train, y_train, loss, optimizer, EPOCHS, batch_size,
              validation_data=(x_test, y_test), log_name='MNIST_CNN_LSTM')
print('> training time is %.4f minutes' % ((time.time() - starting_time)/60))
torch.save(model.state_dict(), CKPT / 'MNIST_CNN_LSTM.pt')"""),
    md("# (4) Evaluate trained model"),
    code("""score = evaluate(model, x_test, y_test, loss)[0]
print('Mean absolute error of testing set:', score)
plt.plot(history['loss'], label='train MAE'); plt.plot(history['val_loss'], label='test MAE'); plt.legend(); plt.xlabel('epoch')
plt.savefig(FIGS / 'MNIST_CNN_LSTM_curves.png', dpi=150, bbox_inches='tight'); plt.show()"""),
    code("""random_test_index = np.random.choice(len(x_test), size=1)[0]
plt.figure(figsize=(10, 2))
for indx in range(maxToAdd):
    plt.subplot(1, maxToAdd, indx + 1); plt.axis('off'); plt.imshow(x_test[random_test_index, indx, 0], cmap='gray')
est_sum = predict(model, x_test[random_test_index:random_test_index + 1]).item()
print('> actual summation = %d' % y_test[random_test_index].item())
print('> estimated summation = %.3f' % est_sum)
plt.show()
pred = predict(model, x_test).squeeze(1)
exact = (pred.round() == y_test.squeeze(1)).float().mean().item()
print('Tỷ lệ dãy có tổng làm tròn đúng tuyệt đối: %.2f%%' % (100 * exact))
save_result('MNIST_CNN_LSTM', model='MNIST_CNN_LSTM', params=count_params(model), keras_params=1747073,
            epochs=len(history['loss']), epochs_keras=30, train_size=N_TRAIN, test_size=N_TEST,
            train_size_keras=60000, test_size_keras=10000, test_mae=score, exact_round_acc=exact,
            keras_reference_mae=0.6502, seconds=history['total_seconds'],
            seconds_per_epoch=float(np.mean(history['seconds'])))"""),
])

# ---------------------------------------------------------------- 5. Others
write("5. Others/1_segnet.ipynb", [
    md("""# SegNet phân đoạn bàn tay trên ảnh độ sâu (PyTorch)
Chuyển từ `5. Others/1_segnet.ipynb` (dựa trên imlab-uiip/keras-segnet). Ảnh độ sâu Kinect 96×96, 7 lớp (lòng bàn tay, 5 ngón, nền).
Bộ mã hóa 13 Conv kiểu VGG16 + BatchNorm, bộ giải mã đối xứng dùng `UpSampling2D`, Adam lr = 0,0001, batch 8, 15 epoch.

| Keras | PyTorch |
|---|---|
| `models.Sequential()` + `add(layer)` | `nn.Sequential(*layers)` |
| `BatchNormalization()` (momentum 0,99, eps 1e-3) | `nn.BatchNorm2d(c, momentum=0.01, eps=1e-3)` |
| `UpSampling2D()` | `nn.Upsample(scale_factor=2, mode='nearest')` |
| `Reshape((7, 96*96))` + `Permute((2, 1))` + `softmax` + `categorical_crossentropy` | giữ đầu ra `(B, 7, 96, 96)` và dùng `nn.CrossEntropyLoss` theo từng pixel |
| `metrics=['accuracy']` | tỷ lệ pixel dự đoán đúng |

**Lưu ý:** bản Keras gốc có `Reshape((n_classes, img_h*img_w))` áp lên tensor NHWC `(96, 96, 7)`, nên phép reshape này trộn lẫn
trục không gian với trục lớp. Bản PyTorch tính softmax đúng trên trục lớp của từng pixel.

**Ngân sách:** mô hình có khoảng 29,4 triệu tham số; trên CPU em chạy `EPOCHS` epoch thay cho 15 epoch của bản gốc."""),
    code(SETUP),
    code("""n_classes = 7
kernel = 3
img_h = img_w = 96
EPOCHS = int(os.environ.get('BTL03_SEGNET_EPOCHS', '3'))   # bản gốc: 15
print('Số epoch chạy:', EPOCHS)"""),
    md("# (1) Data"),
    code("""import zipfile
from skimage.io import imread
from skimage.transform import resize

if not (DATA / 'segnet').exists():
    with zipfile.ZipFile(DATA / 'depth_hand.zip') as z:
        z.extractall(DATA.parent)          # giải nén ra data/segnet/{train,test}/{depth,labels}

CLASS_COLORS = [255, 43, 85, 128, 170, 212, 0]   # palm, finger 1..5, background (đúng thứ tự bản gốc)

def prepare_segnet_data(root_path):
    loi = sorted(os.listdir(root_path))
    data_x = np.zeros((len(loi), 1, img_h, img_w), dtype=np.float32)
    data_y = np.full((len(loi), img_h, img_w), -100, dtype=np.int64)   # -100: pixel không thuộc lớp nào -> bỏ qua
    for im_ind, fn in enumerate(loi):
        fn = os.path.join(root_path, fn)
        img = np.uint8(resize(imread(fn), (img_h, img_w), order=0, mode='constant', preserve_range=True))
        label = np.uint8(resize(imread(fn.replace('depth', 'labels')), (img_h, img_w), order=0, mode='constant', preserve_range=True))
        data_x[im_ind, 0] = img
        for k, c in enumerate(CLASS_COLORS):
            data_y[im_ind][label == c] = k
    return torch.tensor(data_x), torch.tensor(data_y)

x_train, y_train = prepare_segnet_data(DATA / 'segnet' / 'train' / 'depth')
x_test, y_test = prepare_segnet_data(DATA / 'segnet' / 'test' / 'depth')
print('train:', tuple(x_train.shape), '| test:', tuple(x_test.shape))
print('Tỷ lệ pixel không thuộc 7 màu nhãn: %.4f%%' % (100 * (y_train == -100).float().mean()))"""),
    code("""i = min(1000, len(x_test) - 1)
plt.imshow(x_test[i, 0], cmap='gray'); plt.show()
plt.figure(figsize=(18, 3))
names = ['palm', 'finger 1', 'finger 2', 'finger 3', 'finger 4', 'finger 5', 'background']
for k in range(n_classes):
    plt.subplot(1, 7, k + 1); plt.imshow(y_test[i] == k, cmap='gray'); plt.title(names[k]); plt.axis('off')
plt.show()"""),
    md("# (2) Declare model"),
    code("""def cbr(cin, cout):
    return [nn.Conv2d(cin, cout, kernel, padding=kernel // 2), nn.BatchNorm2d(cout), nn.ReLU()]

encoding_layers = (cbr(1, 64) + cbr(64, 64) + [nn.MaxPool2d(2)]
                   + cbr(64, 128) + cbr(128, 128) + [nn.MaxPool2d(2)]
                   + cbr(128, 256) + cbr(256, 256) + cbr(256, 256) + [nn.MaxPool2d(2)]
                   + cbr(256, 512) + cbr(512, 512) + cbr(512, 512) + [nn.MaxPool2d(2)]
                   + cbr(512, 512) + cbr(512, 512) + cbr(512, 512) + [nn.MaxPool2d(2)])
up = lambda: nn.Upsample(scale_factor=2, mode='nearest')
decoding_layers = ([up()] + cbr(512, 512) + cbr(512, 512) + cbr(512, 512)
                   + [up()] + cbr(512, 512) + cbr(512, 512) + cbr(512, 256)
                   + [up()] + cbr(256, 256) + cbr(256, 256) + cbr(256, 128)
                   + [up()] + cbr(128, 128) + cbr(128, 64)
                   + [up()] + cbr(64, 64) + [nn.Conv2d(64, n_classes, 1), nn.BatchNorm2d(n_classes)])

autoencoder = keras_init(nn.Sequential(*encoding_layers, *decoding_layers))
summary(autoencoder, (1, img_h, img_w))
n_bn = sum(m.num_features for m in autoencoder.modules() if isinstance(m, nn.BatchNorm2d))
print('Tham số học được + running mean/var của BatchNorm:', count_params(autoencoder) + 2 * n_bn, '| Keras: 29.458.211')"""),
    md("# (3) Train defined model"),
    code("""lr = 0.0001
batch_size = 8
optimizer = keras_adam(autoencoder.parameters(), lr)
loss = nn.CrossEntropyLoss(ignore_index=-100)

def pixel_acc(out, y):
    m = y != -100
    return ((out.argmax(1) == y) & m).sum().item() / max(m.sum().item(), 1)

start_time = time.time()
history = fit(autoencoder, x_train, y_train, loss, optimizer, EPOCHS, batch_size,
              validation_data=(x_test, y_test), metric_fn=pixel_acc, log_name='SegNet')
training_time = time.time() - start_time
print('> training time: ' + str(training_time) + 's')
torch.save(autoencoder.state_dict(), CKPT / 'SegNet.pt')"""),
    md("# (4) Evaluate trained model"),
    code("""score = evaluate(autoencoder, x_test, y_test, loss, pixel_acc, batch_size=16)
print('Test loss:', score[0])
print('Test accuracy:', score[1])
pred = predict(autoencoder, x_test, batch_size=16).argmax(1)
valid = y_test != -100
ious = []
for k in range(n_classes):
    inter = ((pred == k) & (y_test == k) & valid).sum().item(); union = (((pred == k) | (y_test == k)) & valid).sum().item()
    ious.append(inter / union if union else float('nan'))
for k, v in enumerate(ious): print('%-10s IoU = %.4f' % (names[k], v))
print('mIoU = %.4f' % np.nanmean(ious))"""),
    code("""COLORS = np.array([[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0], [0.5, 0, 0], [0.5, 0, 0.5], [0.5, 0.5, 0], [1, 1, 1]])
plt.figure(figsize=(12, 4))
for j, ran_ind in enumerate(np.random.choice(len(x_test), 2, replace=False)):
    plt.subplot(2, 3, 3 * j + 1); plt.imshow(x_test[ran_ind, 0], cmap='gray'); plt.title('ảnh độ sâu'); plt.axis('off')
    plt.subplot(2, 3, 3 * j + 2); plt.imshow(COLORS[y_test[ran_ind].clamp(min=0)]); plt.title('nhãn thật'); plt.axis('off')
    plt.subplot(2, 3, 3 * j + 3); plt.imshow(COLORS[pred[ran_ind]]); plt.title('SegNet dự đoán'); plt.axis('off')
plt.savefig(FIGS / 'SegNet_samples.png', dpi=150, bbox_inches='tight'); plt.show()
save_result('1_segnet', model='SegNet', params=count_params(autoencoder), keras_params=29458211, epochs=len(history['loss']),
            epochs_keras=15, train_size=len(x_train), test_size=len(x_test), test_loss=score[0], test_pixel_acc=score[1],
            miou=float(np.nanmean(ious)), keras_reference_acc=0.7732, seconds=training_time,
            seconds_per_epoch=float(np.mean(history['seconds'])))"""),
])

write("5. Others/2_obj_detection.ipynb", [
    md("""# Phát hiện ô tô bằng mạng tích chập hoàn toàn (PyTorch)
Chuyển từ `5. Others/2_obj_detection.ipynb` (dựa trên HTuennermann/Vehicle-Detection-and-Tracking).
Mạng học phân loại ô 64×64 có xe / không xe (nhãn +1 / −1, đầu ra `tanh`, MSE), sau đó chạy **cùng trọng số**
trên cả ảnh lớn để tạo bản đồ nhiệt vị trí xe.

| Keras | PyTorch |
|---|---|
| `Lambda(lambda x: x/127.5 - 1.)` | thực hiện trong `forward`: `x / 127.5 - 1` |
| `Conv2D(128, (8, 8), name='dense1')` | `nn.Conv2d(10, 128, 8)` đóng vai lớp kết nối đầy đủ |
| `get_conv(input_shape=(None, None, 3), filename='localize.h5')` | cùng `nn.Module` nhận ảnh kích thước bất kỳ, nạp `state_dict` |
| `compile(loss='mse', optimizer='adam', metrics=['accuracy'])` | `nn.MSELoss()`, Adam lr 0,001, eps 1e-7; độ chính xác theo quy tắc Keras `mean(y == round(pred))` |
| ảnh NHWC từ `imread` | `permute(0, 3, 1, 2)` sang NCHW |"""),
    code(SETUP),
    md("# (1) Data"),
    code("""import glob, zipfile
from skimage.io import imread
from sklearn.model_selection import train_test_split

if not (DATA / 'obj_detection').exists():
    with zipfile.ZipFile(DATA / 'car_data.zip') as z:
        z.extractall(DATA.parent)          # giải nén ra data/obj_detection/{vehicles,non-vehicles}

cars = sorted(glob.glob(str(DATA / 'obj_detection' / 'vehicles' / '*' / '*.png')))
non_cars = sorted(glob.glob(str(DATA / 'obj_detection' / 'non-vehicles' / '*' / '*.png')))
Y = np.concatenate([np.ones(len(cars)), np.zeros(len(non_cars)) - 1])
X = np.array([imread(name)[:, :, :3] for name in cars + non_cars])
print(len(cars), 'ảnh xe,', len(non_cars), 'ảnh không xe; X.dtype =', X.dtype, X.shape)"""),
    code("""X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.30, random_state=42)
# skimage đọc PNG thành uint8 0..255; Lambda(x/127.5 - 1) của bản gốc giả định đúng thang này
Xtr = torch.tensor(X_train.astype('float32')).permute(0, 3, 1, 2).contiguous()
Xte = torch.tensor(X_test.astype('float32')).permute(0, 3, 1, 2).contiguous()
Ytr = torch.tensor(Y_train, dtype=torch.float32).unsqueeze(1); Yte = torch.tensor(Y_test, dtype=torch.float32).unsqueeze(1)
print('X_train shape:', tuple(Xtr.shape)); print(len(Xtr), 'train samples'); print(len(Xte), 'test samples')"""),
    md("# (2) Declare model"),
    code("""class CarConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 10, 3, padding=1)
        self.conv2 = nn.Conv2d(10, 10, 3, padding=1)
        self.pool = nn.MaxPool2d(8)
        self.drop1 = nn.Dropout(0.25)
        self.dense1 = nn.Conv2d(10, 128, 8)
        self.drop2 = nn.Dropout(0.5)
        self.dense2 = nn.Conv2d(128, 1, 1)
    def forward(self, x):                   # x: (N, 3, H, W), giá trị 0..255
        x = x / 127.5 - 1.0
        x = self.pool(torch.relu(self.conv2(torch.relu(self.conv1(x)))))
        x = self.drop2(torch.relu(self.dense1(self.drop1(x))))
        return torch.tanh(self.dense2(x))   # (N, 1, H/8 - 7, W/8 - 7)

def get_conv(filename=None):
    model = keras_init(CarConv())
    if filename:
        model.load_state_dict(torch.load(filename))
    return model

model = get_conv()
train_model = nn.Sequential(model, nn.Flatten())   # model.add(Flatten()) khi huấn luyện trên ô 64x64
summary(train_model, (3, 64, 64))"""),
    md("# (3) Train defined model"),
    code("""def keras_binary_acc(out, y):
    return (torch.round(out) == y).float().mean().item()

optimizer = keras_adam(train_model.parameters(), 0.001)
history = fit(train_model, Xtr, Ytr, nn.MSELoss(), optimizer, epochs=5, batch_size=128,
              validation_data=(Xte, Yte), metric_fn=keras_binary_acc, log_name='Car_detection')
score = evaluate(train_model, Xte, Yte, nn.MSELoss(), keras_binary_acc)
sign_acc = (torch.sign(predict(train_model, Xte)) == Yte).float().mean().item()
print('Test score:', score[0])
print('Test accuracy (quy tắc Keras, round):', score[1])
print('Test accuracy (theo dấu đầu ra):', sign_acc)
torch.save(model.state_dict(), CKPT / 'localize.pt')"""),
    md("# (4) Evaluate trained model"),
    code("""heatmodel = get_conv(filename=CKPT / 'localize.pt').eval()

def locate():
    data = imread(str(DATA / 'test.jpg'))
    with torch.no_grad():
        heatmap = heatmodel(torch.tensor(data, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0))[0, 0].numpy()
    sel_heatmap = heatmap > 0.99
    xx, yy = np.meshgrid(np.arange(heatmap.shape[1]), np.arange(heatmap.shape[0]))
    H, W = data.shape[:2]
    for i, j in zip(xx[sel_heatmap], yy[sel_heatmap]):
        # mỗi ô bản đồ nhiệt ứng với cửa sổ 64x64, bước 8 pixel trên ảnh gốc
        y0, x0, y1, x1 = j*8, i*8, min(j*8+64, H-1), min(i*8+64, W-1)
        data[y0:y1, x0] = (0, 255, 0); data[y0:y1, x1] = (0, 255, 0)
        data[y0, x0:x1] = (0, 255, 0); data[y1, x0:x1] = (0, 255, 0)
    return heatmap, sel_heatmap, data

hm, sel_hm, annotated = locate()
plt.figure(figsize=(10, 20))
plt.subplot(3, 1, 1); plt.title('Heatmap'); plt.imshow(hm)
plt.subplot(3, 1, 2); plt.title('Car Area'); plt.imshow(sel_hm)
plt.subplot(3, 1, 3); plt.title('Detected Cars'); plt.imshow(annotated)
plt.savefig(FIGS / 'Car_detection_test.png', dpi=110, bbox_inches='tight'); plt.show()
print('Kích thước bản đồ nhiệt:', hm.shape, '| số ô vượt ngưỡng 0,99:', int(sel_hm.sum()))
save_result('2_obj_detection', model='CarConv (FCN)', params=count_params(model), keras_params=83367, epochs=5, epochs_keras=5,
            train_size=len(Xtr), test_size=len(Xte), test_mse=score[0], test_acc_keras_rule=score[1], test_acc_sign=sign_acc,
            keras_reference_acc=0.9523, seconds=history['total_seconds'], heatmap_cells_over_099=int(sel_hm.sum()))"""),
])
