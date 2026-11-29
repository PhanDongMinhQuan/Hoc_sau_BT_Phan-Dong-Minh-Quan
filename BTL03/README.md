# BTL03 – Chuyển các ví dụ Keras của học phần Học sâu sang PyTorch

Học phần Học sâu (858048), lớp DDU1231, giảng viên TS. Đỗ Như Tài.
Sinh viên thực hiện (bài cá nhân): Phan Đồng Minh Quân (3123580038).

13 notebook trong `notebooks/` tương ứng 1-1 với 13 notebook Keras trong `examples.zip` của giảng viên, cùng tên thư mục và tên tệp.
Mọi notebook đã chạy và lưu output ngay trong tệp `.ipynb`.

## Cấu trúc thư mục

```
notebooks/            13 notebook PyTorch đã chạy (giữ cấu trúc của examples/)
src/keras_compat.py   module dùng chung: khởi tạo như Keras, fit/evaluate/predict, summary, callback
tools/                build_notebooks.py (sinh notebook), run_notebooks.py (chạy notebook),
                      make_excel.py, make_report.py (sinh Excel và báo cáo từ kết quả chạy)
logs/                 lịch sử từng epoch của mỗi lần huấn luyện (CSV)
results/              kết quả cuối của mỗi notebook (JSON)
figures/              hình vẽ dùng trong báo cáo
BaoCao_BTL03_Keras_sang_PyTorch.docx / .pdf
BTL03_Ke_hoach_va_Nhat_ky.xlsx
```

## Cài đặt

```
pip install -r requirements.txt
```

Em chạy với Python 3.14, PyTorch 2.14 (bản CPU), torchvision 0.29. Trên Windows nếu gặp lỗi
`OMP: Error #15` thì đặt biến môi trường `KMP_DUPLICATE_LIB_OK=TRUE` (các notebook đã tự đặt).

## Dữ liệu

Thư mục `data/` không nộp kèm vì dung lượng lớn. Cần đặt các tệp sau:

| Tệp | Nguồn | Dùng cho |
|---|---|---|
| `data/mnist.npz` | https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz (cùng tệp `keras.datasets.mnist` tải về) | MNIST MLP, MNIST CNN, CNN + LSTM |
| `data/fer2013.zip` (chứa `fer2013.csv`) | https://www.kaggle.com/datasets/deadskull7/fer2013 | Emotion CNN (2 notebook) |
| `data/depth_hand.zip` | `examples.zip`, thư mục `5. Others` | SegNet |
| `data/car_data.zip`, `data/test.jpg` | `examples.zip`, thư mục `5. Others` | Phát hiện ô tô |
| `data/gender/*.npy` (4 tệp) | thư mục Google Drive ghi trong notebook Gender gốc | Gender CNN (2 notebook) |

Hai tệp zip của SegNet và phát hiện ô tô được notebook tự giải nén. Bốn tệp `.npy` của bộ WIKI (khoảng 590 MB) đặt nguyên tên trong `data/gender/`;
nếu thiếu, hai notebook Gender chỉ kiểm tra kiến trúc và bỏ qua phần huấn luyện.

## Chạy lại

Mở notebook bằng Jupyter và chạy từ trên xuống, hoặc chạy hàng loạt:

```
python tools/run_notebooks.py 8 "1. MLP/MNIST_MLP.ipynb" "5. Others/2_obj_detection.ipynb"
```

Tham số đầu là số luồng CPU. Máy của em không có GPU nên một số notebook chạy ít epoch hơn bản gốc. Số epoch đọc từ biến môi trường,
muốn chạy đủ như bản Keras thì đặt:

| Biến môi trường | Giá trị đã chạy | Bản gốc |
|---|---|---|
| `BTL03_MNIST_CNN_EPOCHS` | 15 | 30 |
| `BTL03_EMOTION_EPOCHS` | 4 | 15 |
| `BTL03_EMOTION_AUG_EPOCHS` | 2 | 100 (EarlyStopping dừng ở 57) |
| `BTL03_SEGNET_EPOCHS` | 3 | 15 |
| `BTL03_LSTM_NTRAIN`, `BTL03_LSTM_NTEST`, `BTL03_LSTM_EPOCHS` | 12000, 2000, 10 | 60000, 10000, 30 |
| `BTL03_GENDER_EPOCHS` | 10 | 30 |
| `BTL03_GENDER_CB_EPOCHS` | 10 | 100000 (EarlyStopping dừng ở 32) |

Sau khi chạy xong, cập nhật Excel và báo cáo:

```
python tools/make_excel.py
python tools/make_report.py
powershell -File tools/export_pdf.ps1
python tools/toc_pages.py
```

`export_pdf.ps1` dùng Microsoft Word để xuất PDF. `toc_pages.py` đọc số trang của từng tiêu đề trong PDF; chạy lại
`make_report.py` và `export_pdf.ps1` một lần nữa để mục lục có số trang đúng.
