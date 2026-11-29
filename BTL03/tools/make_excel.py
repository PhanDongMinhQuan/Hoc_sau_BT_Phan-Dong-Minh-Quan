"""Tạo tệp Excel kế hoạch thực hiện và nhật ký thực nghiệm BTL03 từ results/*.json."""
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from common import same_epoch_rows, KERAS_REF, MEMBERS, ORDER, ROOT, STAGES, load, pytorch_result, thousands

OUT = ROOT / "BTL03_Ke_hoach_va_Nhat_ky.xlsx"
FONT = "Times New Roman"
HEAD = PatternFill("solid", fgColor="1F4E79")
ALT = PatternFill("solid", fgColor="EEF3F8")
THIN = Side(style="thin", color="B7C4D1")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

NOTES = {
    "getting_started": "Bản gốc in phiên bản TensorFlow; bản mới in phiên bản PyTorch và kiểm tra CUDA.",
    "Iris": "Bản gốc không dùng Keras. Giữ GaussianNB, thêm bộ phân loại Bayes viết bằng tensor PyTorch.",
    "colab": "Các lệnh chỉ chạy trên Colab (mount Drive, !pip) giữ dạng chú thích.",
    "Func_apxm_MLP": "Chạy đủ ba thí nghiệm A, B, C như bản gốc (36 mô hình).",
    "MNIST_MLP": "Đủ 60.000/10.000 ảnh và 30 epoch như bản gốc.",
    "MNIST_CNN": "Đủ dữ liệu; giảm từ 30 xuống 15 epoch vì chạy trên CPU.",
    "2_Human_Gender_CNN": "Đủ 11.938/5.968 ảnh WIKI; 10/30 epoch. Vài epoch đầu cả Keras và PyTorch đều ở mức lớp đông nhất (78,85%).",
    "4_Human_Gender_CNN_callbacks": "ModelCheckpoint, EarlyStopping, ReduceLROnPlateau; tối đa 10 epoch trên CPU, nạp lại checkpoint val_loss nhỏ nhất.",
    "3_Emotion_Reg_CNN": "Đủ 28.709/3.589 ảnh; 19 triệu tham số nên chỉ chạy được 4/15 epoch trên CPU.",
    "4_Emotion_Reg_CNN_augment": "Chỉ chạy 2 epoch nên EarlyStopping chưa kích hoạt. Sau 2 epoch mạng gần như chỉ đoán lớp happy (25%), giống log Keras ở 2 epoch đầu (25,27%, 25,36%).",
    "MNIST_CNN_LSTM": "Giữ maxToAdd = 8 và seed 2018; sinh 12.000/2.000 dãy thay cho 60.000/10.000, 10/30 epoch (khoảng 940 bước cập nhật, bằng 2 epoch Keras).",
    "1_segnet": "Đủ 2.450/1.050 ảnh; 29,4 triệu tham số nên chạy 3/15 epoch. Keras đếm cả 15.886 giá trị thống kê của BatchNorm vào tổng tham số.",
    "2_obj_detection": "Đủ 17.760 ảnh, 5 epoch như bản gốc; độ chính xác tính theo quy tắc round của Keras.",
}


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row, c)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=12)
        cell.fill = HEAD
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER


def style_body(ws, r0, r1, ncol, center=()):
    for r in range(r0, r1 + 1):
        for c in range(1, ncol + 1):
            cell = ws.cell(r, c)
            cell.font = Font(name=FONT, size=12, bold=cell.font.bold)
            cell.alignment = Alignment(horizontal="center" if c in center else "left", vertical="center", wrap_text=True)
            cell.border = BORDER
            if (r - r0) % 2 == 1:
                cell.fill = ALT


def title(ws, text, sub):
    ws["A1"] = text
    ws["A1"].font = Font(name=FONT, size=16, bold=True, color="1F4E79")
    ws["A2"] = sub
    ws["A2"].font = Font(name=FONT, size=12, italic=True, color="44546A")
    ws.row_dimensions[1].height = 26


wb = Workbook()
wb.properties.creator = wb.properties.lastModifiedBy = "Phan Đồng Minh Quân"
# ------------------------------------------------------------------ Kế hoạch
ws = wb.active
ws.title = "Kế hoạch thực hiện"
title(ws, "KẾ HOẠCH THỰC HIỆN – BÀI TẬP LỚN 03 (CÁ NHÂN)",
      "Học sâu – Chuyển mã nguồn Keras sang PyTorch – Lớp DDU1231 – Giảng viên: TS. Đỗ Như Tài")
hdr = ["STT", "Họ và tên", "MSSV", "Hình thức"]
for j, h in enumerate(hdr, 1):
    ws.cell(4, j, h)
style_header(ws, 4, len(hdr))
for i, (name, mssv, role, share) in enumerate(MEMBERS, 1):
    for j, v in enumerate([i, name, int(mssv), role], 1):
        ws.cell(4 + i, j, v)
    ws.cell(4 + i, 3).number_format = "0"
style_body(ws, 5, 4 + len(MEMBERS), len(hdr), center=(1, 3, 4))

r0 = 6 + len(MEMBERS)
ws.cell(r0, 1, "Các giai đoạn thực hiện").font = Font(name=FONT, size=13, bold=True, color="1F4E79")
hdr2 = ["STT", "Giai đoạn", "Nhiệm vụ chính", "Sản phẩm"]
for j, h in enumerate(hdr2, 1):
    ws.cell(r0 + 1, j, h)
style_header(ws, r0 + 1, len(hdr2))
for i, st in enumerate(STAGES, 1):
    for j, v in enumerate((i,) + st, 1):
        ws.cell(r0 + 1 + i, j, v)
style_body(ws, r0 + 2, r0 + 1 + len(STAGES), len(hdr2), center=(1,))
for j, w in enumerate([7, 30, 62, 36], 1):
    ws.column_dimensions[chr(64 + j)].width = w
for r in range(r0 + 2, r0 + 2 + len(STAGES)):
    ws.row_dimensions[r].height = 48

# ------------------------------------------------------------------ Nhật ký
ws = wb.create_sheet("Nhật ký thực nghiệm")
title(ws, "NHẬT KÝ THỰC NGHIỆM – CHUYỂN 13 NOTEBOOK KERAS SANG PYTORCH",
      "Mỗi dòng là một notebook. Kết quả Keras lấy từ output có sẵn trong notebook của giảng viên (chạy GPU); "
      "kết quả PyTorch chạy trên CPU của em. Log từng epoch nằm trong thư mục logs/.")
hdr = ["STT", "Notebook", "Nội dung", "Có dùng Keras", "Tham số PyTorch", "Tham số Keras", "Dữ liệu train / test",
       "Epoch chạy / bản gốc", "Kết quả PyTorch", "Kết quả Keras (bản gốc)", "Keras tại cùng thời điểm", "Thời gian huấn luyện (phút)",
       "Luồng CPU", "Ghi chú"]
for j, h in enumerate(hdr, 1):
    ws.cell(4, j, h)
style_header(ws, 4, len(hdr))
SAME = {k: f"{lab}: {b} ({note.split(' (')[0].lower()})" for k, lab, a, b, note in same_epoch_rows()}
for i, (rel, key, desc, uses) in enumerate(ORDER, 1):
    r = load(key) if key else None
    note_key = key or ("getting_started" if "getting_started" in rel and "colab" not in rel else
                       "Iris" if "Iris" in rel else "colab")
    if key is None:
        row = [i, rel, desc, uses, "—", "—", "—", "—", "Chạy được", "—", "—", "—", "—", NOTES[note_key]]
    else:
        params = r.get("params") if r else None
        kparams = r.get("keras_params", params) if r else None
        if key == "Func_apxm_MLP":
            params, kparams = "65 (B = 16)", "65 (B = 16)"
        if key == "1_segnet" and params:
            params = f"{thousands(params)} (+15.886 thống kê BN)"
            kparams = 29458211
        data = (f"{thousands(r['train_size'])} / {thousands(r['test_size'])}"
                if r and "train_size" in r else ("Lưới 32×32 / lưới 10×10" if key == "Func_apxm_MLP" else "Thiếu dữ liệu"))
        ep = f"{r['epochs']} / {r['epochs_keras']}" if r and "epochs_keras" in r else (
            "Như bản gốc" if key == "Func_apxm_MLP" else "—")
        secs = r.get("seconds") if r else None
        row = [i, rel, desc, uses, params if params is not None else "—", kparams if kparams is not None else "—",
               data, ep, pytorch_result(key, r), KERAS_REF[key], SAME.get(key, "—"),
               round(secs / 60, 1) if secs else "—", r.get("threads") if r else "—", NOTES[key]]
    for j, v in enumerate(row, 1):
        cell = ws.cell(4 + i, j, v)
        if j in (5, 6) and isinstance(v, int):
            cell.number_format = "#,##0"
style_body(ws, 5, 4 + len(ORDER), len(hdr), center=(1, 4, 5, 6, 7, 8, 12, 13))
for j, w in enumerate([6, 40, 28, 10, 13, 13, 16, 13, 30, 28, 30, 13, 9, 60], 1):
    ws.column_dimensions[ws.cell(4, j).column_letter].width = w
for r in range(5, 5 + len(ORDER)):
    ws.row_dimensions[r].height = 48
ws.freeze_panes = "C5"

for s in wb.worksheets:
    s.sheet_view.showGridLines = False
    s.page_setup.orientation = "landscape"
    s.page_setup.fitToWidth = 1
wb.save(OUT)
print("Đã tạo", OUT)
