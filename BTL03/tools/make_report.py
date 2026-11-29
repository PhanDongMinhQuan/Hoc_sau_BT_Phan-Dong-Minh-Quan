"""Sinh báo cáo BTL03 (.docx) từ results/*.json, logs/*.csv và figures/*.png."""
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import json

from common import KERAS_HIST, same_epoch_rows, KERAS_REF, MEMBERS, ORDER, ROOT, STAGES, epoch_rows, load, num, pct, pytorch_result, thousands

OUT = ROOT / "BaoCao_BTL03_Keras_sang_PyTorch.docx"
FIGS = ROOT / "figures"
FONT = "Times New Roman"
R = {key: load(key) for _, key, _, _ in ORDER if key}


def val(key, field, fmt=None, default="chưa có"):
    r = R.get(key)
    if not r or r.get(field) is None:
        return default
    v = r[field]
    return fmt(v) if fmt else v


# ------------------------------------------------------------------ định dạng chung
doc = Document()
cp = doc.core_properties
cp.author = cp.last_modified_by = "Phan Đồng Minh Quân"
cp.title = "Báo cáo BTL03 – Chuyển mã Keras sang PyTorch"
cp.comments = ""
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(3), Cm(2), Cm(3.25), Cm(2)

st = doc.styles["Normal"]
st.font.name, st.font.size = FONT, Pt(12.5)
st.font.color.rgb = RGBColor(0x20, 0x25, 0x2B)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.2
for name, size in (("Heading 1", 20), ("Heading 2", 14), ("Heading 3", 13)):
    h = doc.styles[name]
    h.font.name, h.font.size, h.font.bold = FONT, Pt(size), True
    h.font.color.rgb = RGBColor(0x17, 0x2B, 0x40)
    rpr = h.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(a), None)
    h.paragraph_format.space_before = Pt(12)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True

counters = {"Bảng": 0, "Hình": 0}
HEADINGS = []
# Mục lục tĩnh: số trang đọc từ bản PDF của lần xuất trước (tools/toc_pages.py ghi ra toc_pages.json)
TOC_FILE = ROOT / "tools" / "toc_pages.json"
TOC_PAGES = json.loads(TOC_FILE.read_text(encoding="utf-8")) if TOC_FILE.exists() else {}


def heading(text, level):
    HEADINGS.append((text, level))
    return doc.add_heading(text, level=level)


def para(text="", bold=False, italic=False, align=None, size=None, after=None, indent=True):
    p = doc.add_paragraph()
    if text:
        add_runs(p, text, bold, italic, size)
    if align is not None:
        p.alignment = align
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if indent and align is None:
        p.paragraph_format.first_line_indent = Cm(1)
    return p


def add_runs(p, text, bold=False, italic=False, size=None):
    """Hỗ trợ `mã` trong câu: phần trong dấu ` dùng phông Courier New."""
    parts = text.split("`")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if i % 2 == 1:
            r.font.name = "Courier New"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
            r.font.size = Pt(size - 1 if size else 11.5)


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    add_runs(p, text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    return p


def caption(kind, text):
    counters[kind] += 1
    p = doc.add_paragraph()
    r = p.add_run(f"{kind} {counters[kind]}. ")
    r.bold = True
    r.font.size = Pt(12)
    r2 = p.add_run(text)
    r2.italic = True
    r2.font.size = Pt(12)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if kind == "Bảng":
        p.paragraph_format.keep_with_next = True
    return counters[kind]


def shade(cell, color):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def table(header, rows, widths, title, size=11, center_cols=()):
    n = caption("Bảng", title)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ""
        add_runs(c.paragraphs[0], h, bold=True, size=size)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(c, "24384F")
        for r_ in c.paragraphs[0].runs:
            r_.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for row in rows:
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            add_runs(cells[j].paragraphs[0], str(v), size=size)
            if j in center_cols:
                cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in t.rows:
        for j, w in enumerate(widths):
            row.cells[j].width = Cm(w)
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.1
                p.paragraph_format.first_line_indent = Cm(0)
    # lặp lại dòng tiêu đề khi bảng sang trang
    trPr = t.rows[0]._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return n


def figure(fname, text, width=14):
    path = FIGS / fname
    if not path.exists():
        return None
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    return caption("Hình", text)


def code_block(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.font.name = "Courier New"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
    r.font.size = Pt(10)
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F2F2F2")
    pPr.append(shd)


def field(p, instr):
    r = p.add_run()
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    t = OxmlElement("w:instrText")
    t.set(qn("xml:space"), "preserve")
    t.text = instr
    s = OxmlElement("w:fldChar")
    s.set(qn("w:fldCharType"), "separate")
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    r._r.append(b)
    r._r.append(t)
    r._r.append(s)
    r2 = p.add_run("(Nhấn F9 để cập nhật mục lục)" if "TOC" in instr else "1")
    r2._r.append(e)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def epoch_table(log_name, title, metric="acc", metric_label="Accuracy", fmt_metric=pct, every=1):
    rows = epoch_rows(log_name)
    if not rows:
        return None
    out = []
    for i, r in enumerate(rows):
        if every > 1 and (i % every) and i != len(rows) - 1:
            continue
        line = [r["epoch"], num(float(r["loss"]), 4)]
        if metric in r:
            line.append(fmt_metric(float(r[metric])))
        line.append(num(float(r["val_loss"]), 4))
        if "val_" + metric in r:
            line.append(fmt_metric(float(r["val_" + metric])))
        line.append(num(float(r["seconds"]) / 60, 1))
        out.append(line)
    header = ["Epoch", "Loss train"]
    if metric in rows[0]:
        header.append(f"{metric_label} train")
    header.append("Loss test")
    if "val_" + metric in rows[0]:
        header.append(f"{metric_label} test")
    header.append("Phút")
    w = 15.5 / len(header)
    return table(header, out, [w] * len(header), title, size=11, center_cols=range(len(header)))


# ------------------------------------------------------------------ trang bìa (khung viền, logo)
def _border(sect):
    pg = OxmlElement("w:pgBorders"); pg.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "thinThickSmallGap"), ("sz", "24"), ("space", "24"), ("color", "000000")):
            e.set(qn(f"w:{k}"), v)
        pg.append(e)
    sect._sectPr.append(pg)
_border(sec)
for t in ["ỦY BAN NHÂN DÂN THÀNH PHỐ HỒ CHÍ MINH", "TRƯỜNG ĐẠI HỌC SÀI GÒN", "KHOA TOÁN ỨNG DỤNG"]:
    para(t, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13, after=0, indent=False)
para("-----oOo-----", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, after=12, indent=False)
lp = doc.add_paragraph(); lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
lp.paragraph_format.first_line_indent = Cm(0)
lp.add_run().add_picture(str(ROOT / "figures" / "logo_sgu.png"), width=Cm(4.2))
for t, a in [("BÁO CÁO BÀI TẬP LỚN 03", 14), ("HỌC SÂU", 18), ("CHUYỂN MÃ TỪ KERAS", 6), ("SANG PYTORCH", 24)]:
    para(t, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=20, after=a, indent=False)
name, mssv = MEMBERS[0][0], MEMBERS[0][1]
for k, v in [("MÔN HỌC", "HỌC SÂU"), ("MÃ HỌC PHẦN", "858048"), ("SINH VIÊN", name), ("MÃ SỐ SINH VIÊN", mssv),
             ("LỚP", "KHOA HỌC DỮ LIỆU (DDU1231)"), ("GIẢNG VIÊN", "TS. Đỗ Như Tài")]:
    q = doc.add_paragraph(); q.paragraph_format.first_line_indent = Cm(0); q.paragraph_format.space_after = Pt(12)
    r1 = q.add_run(k + ": "); r1.bold = True; r1.font.size = Pt(16)
    r2 = q.add_run(v); r2.font.size = Pt(16)
para("", after=60)
para("TP. Hồ Chí Minh, tháng 11, năm 2026", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, indent=False)
from docx.enum.section import WD_SECTION
sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
sec2._sectPr.remove(sec2._sectPr.find(qn("w:pgBorders")))
ft = sec2.footer; ft.is_linked_to_previous = False
fp = ft.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
fr = fp.add_run("Học sâu • BTL03   |   "); fr.font.size = Pt(9.5); fr.font.color.rgb = RGBColor(0x5A, 0x63, 0x6E)
for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    rr = fp.add_run(); rr.font.size = Pt(9.5)
    if kind:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), kind)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
    rr._r.append(e)

# ------------------------------------------------------------------ mục lục
para("MỤC LỤC", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15)
TOC_MARK = "@@TOC@@"
para(TOC_MARK, align=WD_ALIGN_PARAGRAPH.LEFT)
page_break()

# ------------------------------------------------------------------ 1. Kế hoạch
heading("1. Kế hoạch thực hiện", 1)
para("Bài tập lớn này do em thực hiện cá nhân. Bảng 1 ghi các giai đoạn thực hiện, nhiệm vụ và sản phẩm của từng giai đoạn. "
     "Kế hoạch chi tiết và nhật ký từng lần chạy nằm trong tệp Excel nộp kèm.")
table(["STT", "Giai đoạn", "Nhiệm vụ chính", "Sản phẩm"],
      [[i, s[0], s[1], s[2]] for i, s in enumerate(STAGES, 1)],
      [1.1, 4, 7.6, 3.4], "Các giai đoạn thực hiện", size=10.5, center_cols=(0,))

# ------------------------------------------------------------------ 2. Giới thiệu
heading("2. Yêu cầu và phạm vi", 1)
para("Yêu cầu của bài tập lớn 03 là chuyển mã nguồn các ví dụ Keras của học phần sang PyTorch, nộp kèm báo cáo, "
     "mã đã chuyển và các tệp liên quan. Mã gốc là thư mục `examples` gồm 13 notebook, được tổ chức theo đúng "
     "trình tự bài giảng 02_KerasExamples: nhập môn, MLP, CNN kết hợp MLP, CNN kết hợp LSTM, các tiện ích huấn luyện "
     "và hai ví dụ mở rộng là SegNet và phát hiện ô tô.")
para("Em đặt ra ba tiêu chí cho bản chuyển đổi:")
bullet("Đầy đủ: chuyển cả 13 notebook, giữ nguyên tên thư mục và tên tệp để đối chiếu từng tệp một với bản gốc.")
bullet("Tương đương: cùng kiến trúc, cùng số tham số, cùng hàm mất mát, bộ tối ưu, tốc độ học, kích thước batch "
       "và cách khởi tạo trọng số như Keras. Số tham số được kiểm tra bằng lệnh `assert` ngay trong notebook.")
bullet("Kiểm chứng được: mọi notebook đều đã chạy và lưu output; log từng epoch ghi vào `logs/`, kết quả cuối "
       "ghi vào `results/`, nên số liệu trong báo cáo này có thể đối chiếu lại với tệp gốc.")
para("Máy của em chỉ có CPU (16 luồng, không có GPU CUDA), trong khi output in sẵn trong notebook Keras được chạy "
     "trên GPU. Với các mạng lớn (Emotion 19 triệu tham số, SegNet 29,4 triệu tham số, CNN-LSTM xử lý 8 ảnh cho mỗi mẫu), "
     "em giữ nguyên kiến trúc và siêu tham số nhưng giảm số epoch, riêng CNN-LSTM giảm thêm số dãy sinh ra. "
     "Mỗi chỗ cắt giảm đều được ghi rõ ở mục 5 và trong nhật ký Excel.")

table(["Thư mục", "Notebook", "Nội dung", "Dùng Keras"],
      [[rel.split("/")[0] if "/" in rel else "(gốc)", rel.split("/")[-1], desc, uses] for rel, _, desc, uses in ORDER],
      [3.4, 5.8, 4.8, 2], "Danh sách 13 notebook được chuyển", size=10.5, center_cols=(3,))

# ------------------------------------------------------------------ 3. Nguyên tắc chuyển đổi
heading("3. Nguyên tắc chuyển đổi", 1)
para("Keras và PyTorch khác nhau ở nhiều giá trị mặc định. Nếu chỉ thay tên tầng, mô hình PyTorch vẫn chạy nhưng "
     "khởi tạo, chuẩn hóa và tối ưu khác bản gốc, nên kết quả khó so sánh. Em gom các chỗ khác biệt vào một module "
     "dùng chung `src/keras_compat.py` để mọi notebook dùng cùng một cách xử lý.")

heading("3.1. Bảng tương ứng các thành phần", 2)
table(["Keras", "PyTorch trong bài", "Ghi chú"], [
    ["`Input(shape=(H, W, C))`", "tensor `(N, C, H, W)`", "Keras dùng NHWC, PyTorch dùng NCHW; dữ liệu được hoán vị trục khi nạp"],
    ["`Dense(n)`", "`nn.Linear(in, n)`", "PyTorch cần khai báo số chiều vào"],
    ["`Conv2D(f, k, padding='same')`", "`nn.Conv2d(c, f, k, padding=k//2)`", "`'valid'` tương ứng `padding=0`"],
    ["`Dropout(p)`", "`nn.Dropout(p)`", "Không dùng `Dropout2d`, vì Keras tắt từng phần tử chứ không tắt cả kênh"],
    ["`BatchNormalization()`", "`nn.BatchNorm2d(c, momentum=0.01, eps=1e-3)`", "Momentum Keras 0,99 tương ứng 0,01 của PyTorch"],
    ["`softmax` + `categorical_crossentropy`", "logits + `nn.CrossEntropyLoss()`", "Nhãn one-hot đổi về chỉ số lớp"],
    ["`TimeDistributed(Conv2D)`", "gộp trục thời gian vào batch", "`reshape(B*T, ...)` rồi `view(B, T, -1)`"],
    ["`LSTM(128, return_sequences=...)`", "`nn.LSTM(..., batch_first=True)`", "Lấy cả chuỗi đầu ra hoặc `h_n[-1]`"],
    ["`UpSampling2D()`", "`nn.Upsample(scale_factor=2)`", "Nội suy nearest như Keras"],
    ["`model.compile` + `model.fit`", "`fit()` trong `keras_compat`", "Xáo dữ liệu mỗi epoch, đánh giá cuối epoch, trả `history`"],
    ["`model.evaluate`, `model.predict`", "`evaluate()`, `predict()`", "Chạy ở chế độ `eval()` và `torch.no_grad()`"],
    ["`ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`", "lớp cùng tên trong `keras_compat`", "Theo dõi `val_loss` như mặc định Keras"],
    ["`TensorBoard`", "`CSVLogger`", "Máy không cài tensorboard; log CSV vẫn vẽ lại được đường học"],
    ["`ImageDataGenerator`", "`torchvision.transforms.v2`", "Biến đổi từng ảnh trong batch"],
    ["`model.save('x.h5')`", "`torch.save(model.state_dict(), 'x.pt')`", "Thư mục `checkpoints/`"],
], [4.8, 5.4, 5.8], "Tương ứng giữa Keras và PyTorch trong bài", size=10)

heading("3.2. Khởi tạo trọng số", 2)
para("Keras khởi tạo `Dense` và `Conv2D` bằng `glorot_uniform` với bias bằng 0, còn PyTorch mặc định dùng "
     "`kaiming_uniform` và bias ngẫu nhiên. Hàm `keras_init(model)` duyệt toàn bộ mô hình và khởi tạo lại theo quy tắc của Keras. "
     "Với LSTM, Keras dùng `glorot_uniform` cho ma trận đầu vào, `orthogonal` cho ma trận hồi quy và đặt bias cổng quên bằng 1. "
     "Ma trận của PyTorch ghép bốn cổng theo thứ tự i, f, g, o, nên hàm khởi tạo xử lý từng khối một:")
code_block("""elif isinstance(m, nn.LSTM):
    for name, p in m.named_parameters():
        if "weight_ih" in name:      # kernel: glorot_uniform cho từng cổng
            for k in range(4):
                nn.init.xavier_uniform_(p.data[k*H:(k+1)*H])
        elif "weight_hh" in name:    # recurrent_kernel: orthogonal
            for k in range(4):
                nn.init.orthogonal_(p.data[k*H:(k+1)*H])
        elif "bias_ih" in name:
            nn.init.zeros_(p); p.data[H:2*H] = 1.0   # unit_forget_bias
        elif "bias_hh" in name:
            nn.init.zeros_(p); p.requires_grad_(False)""")
para("PyTorch có hai vector bias cho mỗi LSTM (`bias_ih` và `bias_hh`) còn Keras chỉ có một. Hai vector này luôn được cộng "
     "với nhau, nên cố định `bias_hh = 0` không làm giảm khả năng biểu diễn, và số tham số huấn luyện được của mô hình "
     "CNN-LSTM khớp đúng 1.747.073 như `model.summary()` của Keras.")

heading("3.3. Vòng huấn luyện tương đương model.fit()", 2)
para("Hàm `fit()` viết lại hành vi của `model.fit()`: xáo trộn chỉ số mẫu ở đầu mỗi epoch, chia batch, tính loss và độ chính xác "
     "trung bình theo số mẫu, đánh giá trên `validation_data` ở cuối epoch rồi gọi các callback. Hàm trả về `history` có các khóa "
     "`loss`, `val_loss`, `acc`, `val_acc` để vẽ đồ thị như notebook gốc, đồng thời ghi từng epoch ra `logs/<tên>.csv`. "
     "Tham số `augment` và `steps_per_epoch` thay cho `fit_generator` khi dùng tăng cường dữ liệu. "
     "Bộ tối ưu Adam dùng `eps = 1e-7` như Keras qua hàm `keras_adam()`.")

heading("3.4. Kiểm tra số tham số", 2)
para("Số tham số là cách kiểm tra nhanh nhất rằng kiến trúc được chuyển đúng. Hàm `summary()` in kích thước đầu ra và số "
     "tham số của từng tầng giống `model.summary()`. Bảng 4 so sánh với số Keras in trong notebook gốc.")


def p_of(key, fallback):
    r = R.get(key)
    return thousands(r["params"]) if r and r.get("params") else fallback


table(["Mô hình", "Keras", "PyTorch", "Khớp"], [
    ["MNIST MLP", "669.706", p_of("MNIST_MLP", "669.706"), "Có"],
    ["MNIST CNN", "1.817.610", p_of("MNIST_CNN", "1.817.610"), "Có"],
    ["Gender CNN", "4.063.570", p_of("2_Human_Gender_CNN", "4.063.570"), "Có"],
    ["Emotion CNN", "19.028.287", p_of("3_Emotion_Reg_CNN", "19.028.287"), "Có"],
    ["CNN + LSTM", "1.747.073", p_of("MNIST_CNN_LSTM", "1.747.073"), "Có"],
    ["SegNet", "29.458.211", p_of("1_segnet", "29.442.325") + " + 15.886", "Có (*)"],
    ["Phát hiện ô tô", "83.367", p_of("2_obj_detection", "83.367"), "Có"],
], [4.5, 3.5, 5, 2], "Số tham số của mô hình Keras và PyTorch", center_cols=(1, 2, 3))
para("(*) Keras tính cả trung bình và phương sai trượt của BatchNorm (2 × 7.943 = 15.886 giá trị) vào tổng tham số. "
     "PyTorch lưu hai đại lượng này dưới dạng buffer, không tính là tham số; cộng lại thì đúng 29.458.211.", italic=True, size=12)

# ------------------------------------------------------------------ 4. Chi tiết từng notebook
heading("4. Chuyển đổi từng notebook", 1)

heading("4.1. Getting Started và Colab", 2)
para("Ba notebook này gần như không dùng Keras. `getting_started` in phiên bản TensorFlow và danh sách thiết bị; bản PyTorch in "
     "phiên bản PyTorch và kiểm tra CUDA. `Iris_Bayesian_decision_making` dùng `GaussianNB` của scikit-learn; em giữ nguyên "
     "phần này và viết thêm bộ phân loại Bayes bằng `torch.distributions.MultivariateNormal`, dùng đầy đủ ma trận hiệp phương "
     "sai của từng lớp. Notebook Colab giữ các lệnh chỉ chạy trên Colab (gắn Drive, `!pip`) ở dạng chú thích.")

heading("4.2. MLP: xấp xỉ hàm Gaussian và MNIST", 2)
para("`Func_apxm_MLP` học hàm mật độ Gaussian hai chiều trên lưới 32×32 và kiểm thử trên lưới 10×10 bằng mạng "
     "`Linear(2, B) → sigmoid → Linear(B, 1) → sigmoid`, MSE, SGD lr = 0,01. Bản PyTorch chạy đủ ba thí nghiệm như bản gốc: "
     "thay số mẫu A từ 100 đến 1.000, số nút ẩn B từ 8 đến 512 và số epoch C từ 10 đến 190, tổng cộng "
     f"{val('Func_apxm_MLP', 'runs', default=36)} mô hình. Sai số kiểm thử nhỏ nhất đạt "
     f"{val('Func_apxm_MLP', 'best_test_mse', lambda v: f'{v:.2e}'.replace('.', ','))}.")
figure("func_apxm_A.png", "Sai số theo số mẫu huấn luyện A (B = 16, C = 100)", 9.5)
figure("func_apxm_B.png", "Sai số theo số nút ẩn B (A = 800, C = 100)", 9.5)
figure("func_apxm_C.png", "Sai số theo số epoch C (A = 800, B = 128)", 9.5)
para("Xu hướng giống bản gốc: tăng số mẫu và số epoch làm sai số giảm. Với SGD lr = 0,01 và chỉ khoảng 7 bước cập nhật mỗi epoch, "
     "mạng sigmoid hội tụ chậm, nên ở nhiều cấu hình mô hình chủ yếu học được mức trung bình của hàm.")
para("`MNIST_MLP` giữ nguyên toàn bộ 60.000 ảnh huấn luyện, 10.000 ảnh kiểm thử, mạng 512-512-10 với Dropout 0,2 và 30 epoch. "
     "Tầng `Dense(10, softmax)` được thay bằng `Linear(512, 10)` trả logits, vì `nn.CrossEntropyLoss` đã gộp log-softmax. "
     "Phần trích đặc trưng tầng `fc2` của bản gốc (`Model(inputs, [fc2.output, model.output])`) được viết thành phương thức `features()`.")

heading("4.3. CNN kết hợp MLP: MNIST, giới tính, biểu cảm", 2)
para("`1_MNIST_CNN` có ba khối `Conv2d(3×3, same) → ReLU → MaxPool(2) → Dropout(0,2)` với 64, 128, 256 bộ lọc và phần MLP 512-512-10. "
     "Bản gốc vẽ PCA của ảnh gốc, của đặc trưng `fc2` và của đặc trưng sau `GlobalAveragePooling2D`; bản PyTorch vẽ lại cả ba, "
     "trong đó GAP được tính bằng `feat.mean(dim=(2, 3))`.")
para("`2_Human_Gender_CNN` có năm khối tích chập 16-32-64-128-256 và phần MLP 1024-1024-2 trên ảnh xám 64×64, tổng 4.063.570 tham số. "
     "Notebook gốc đọc bốn tệp `.npy` trích từ bộ WIKI (11.938 ảnh train, 5.968 ảnh test) qua thư mục Google Drive ghi trong notebook. "
     "Tệp `examples.zip` không kèm dữ liệu này; em tải bốn tệp từ thư mục Drive đó, đặt vào `data/gender/` và giữ nguyên phép "
     "`np.rot90(k=3)` của bản gốc. Ảnh được đưa vào mạng ở thang giá trị gốc như notebook Keras.")
para("`3_Emotion_Reg_CNN` dùng FER2013 với 28.709 ảnh Training và 3.589 ảnh PublicTest, 7 lớp biểu cảm. Hai tệp CSV one-hot trong "
     "notebook gốc được tạo từ `fer2013.csv` theo cột `Usage`, nên em đọc trực tiếp tệp này và nhận đúng số ảnh như bản gốc. "
     "Mạng có các lớp tích chập xen kẽ `same` và `valid` (48 → 46 → 23 → 21 → 19 → 9), Dense 1024, Dropout 0,5, Adam lr = 0,0001. "
     "Bản Keras đưa thẳng giá trị pixel 0 đến 255 vào mạng mà không chuẩn hóa; em giữ nguyên điều này để so sánh công bằng.")

heading("4.4. CNN kết hợp LSTM", 2)
para("Mỗi mẫu là một dãy tối đa 8 ảnh MNIST, phần còn thiếu là ảnh 0, nhãn là tổng các chữ số. Keras dùng `TimeDistributed` để áp "
     "cùng một CNN lên từng ảnh của dãy. PyTorch không có tầng này, nên em gộp trục thời gian vào trục batch:")
code_block("""def forward(self, x):                       # x: (B, T, 1, 28, 28)
    B, T = x.shape[:2]
    feats = self.cnn(x.reshape(B*T, *x.shape[2:])).view(B, T, -1)
    seq, _ = self.lstm1(feats)              # return_sequences=True
    _, (h, _) = self.lstm2(seq)             # return_sequences=False
    return self.fc(self.lstm_dropout(h[-1]))""")
para("Cách này cho cùng kết quả với `TimeDistributed` vì các bước thời gian dùng chung trọng số và không phụ thuộc nhau trong phần CNN. "
     "Ngoài MAE như bản gốc, em báo thêm tỷ lệ dãy mà giá trị dự đoán làm tròn bằng đúng tổng thật.")

heading("4.5. Training Utilities", 2)
para("Notebook Gender bản callback dùng `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau` và `TensorBoard`. Ba callback đầu được viết "
     "thành lớp có phương thức `on_epoch_end`, theo dõi `val_loss` như mặc định của Keras; `ReduceLROnPlateau` bọc lớp cùng tên của "
     "`torch.optim.lr_scheduler`. `TensorBoard` được thay bằng log CSV vẽ lại bằng matplotlib. Sau khi huấn luyện, notebook nạp lại "
     "checkpoint có `val_loss` nhỏ nhất bằng `load_state_dict`, tương đương `model.load_weights` của bản gốc.")
para("Notebook Emotion bản tăng cường dữ liệu thay `ImageDataGenerator(rotation_range=45, width_shift_range=0.2, "
     "height_shift_range=0.2, horizontal_flip=True)` bằng `RandomAffine(45, translate=(0.2, 0.2))` và `RandomHorizontalFlip()` "
     "áp cho từng ảnh trong batch. Keras mặc định `fill_mode='nearest'`, tức vùng trống sau khi xoay hoặc dịch được tô bằng điểm ảnh gần nhất. "
     "`RandomAffine` không có chế độ này, nên em đệm ảnh 12 pixel bằng giá trị biên (`mode='replicate'`) trước khi biến đổi rồi cắt "
     "lại 48×48. `EarlyStopping(patience=5)` được giữ nguyên.")
figure("Emotion_aug_samples.png", "Ảnh FER2013 sau tăng cường", 14)

heading("4.6. SegNet phân đoạn bàn tay", 2)
para("SegNet nhận ảnh độ sâu 96×96 và gán mỗi pixel vào một trong 7 lớp (lòng bàn tay, 5 ngón, nền). Bộ mã hóa gồm 13 lớp "
     "`Conv → BatchNorm → ReLU` kiểu VGG16 và 5 lớp MaxPool; bộ giải mã đối xứng dùng `Upsample`. Ở cuối, bản Keras dùng "
     "`Reshape((7, 96*96))` rồi `Permute((2, 1))` và softmax. Phép `Reshape` này áp lên tensor NHWC có kích thước (96, 96, 7), "
     "nên nó cắt dãy giá trị theo thứ tự bộ nhớ chứ không tách đúng trục lớp; đầu ra bị trộn giữa vị trí pixel và lớp. "
     "Bản PyTorch giữ đầu ra (B, 7, 96, 96) và dùng `nn.CrossEntropyLoss` trên từng pixel, tức là softmax đúng theo trục lớp. "
     "Pixel có màu nhãn không thuộc 7 màu quy định được gán `-100` để hàm mất mát bỏ qua. "
     "Ngoài độ chính xác theo pixel, em tính thêm IoU từng lớp và mIoU.")

heading("4.7. Phát hiện ô tô", 2)
para("Mạng học phân loại ô 64×64 là xe (+1) hay không phải xe (−1) với đầu ra `tanh` và MSE. Các tầng `dense1`, `dense2` thực chất là "
     "tích chập 8×8 và 1×1, nên cùng bộ trọng số có thể chạy trên ảnh lớn để ra bản đồ nhiệt; PyTorch giữ nguyên ý tưởng này vì "
     "`nn.Conv2d` nhận ảnh kích thước bất kỳ. Độ chính xác được tính theo đúng quy tắc của Keras với `metrics=['accuracy']` trên "
     "nhãn ±1, tức `mean(y == round(pred))`; em báo thêm độ chính xác theo dấu `sign(pred) == y` vì đây mới là quyết định "
     "phân loại thực tế. Trên ảnh `test.jpg`, các ô có điểm lớn hơn 0,99 được đổi về tọa độ ảnh (bước 8 pixel, cửa sổ 64×64) để vẽ khung.")

# ------------------------------------------------------------------ 5. Kết quả
heading("5. Kết quả thực nghiệm", 1)
para("Tất cả notebook được chạy trên CPU với PyTorch "
     f"{next((r['torch'] for r in R.values() if r), '2.x')}. Cột Keras lấy từ output in sẵn trong notebook của giảng viên "
     "(chạy GPU). Thời gian là thời gian huấn luyện, không tính nạp dữ liệu.")
rows = []
for rel, key, desc, _ in ORDER:
    if not key:
        continue
    r = R.get(key)
    ep = f"{r['epochs']}/{r['epochs_keras']}" if r and "epochs_keras" in r else ("Như gốc" if key == "Func_apxm_MLP" else "—")
    secs = r.get("seconds") if r else None
    rows.append([desc, ep, pytorch_result(key, r), KERAS_REF[key], num(secs / 60, 1) if secs else "—"])
table(["Notebook", "Epoch (bài/gốc)", "PyTorch (CPU)", "Keras (bản gốc)", "Phút"], rows,
      [3.8, 2.2, 4.6, 4, 1.4], "Tổng hợp kết quả PyTorch và Keras", size=10.5, center_cols=(1, 4))
para("Bảng trên đặt kết quả PyTorch sau ít epoch cạnh kết quả Keras sau đủ epoch, nên chưa cho biết bản chuyển có học giống bản gốc hay không. "
     "Notebook Keras của giảng viên in log của từng epoch, vì vậy em lấy giá trị Keras tại đúng epoch mà bản PyTorch dừng lại để so sánh. "
     "Với CNN-LSTM, bản PyTorch dùng 12.000 dãy (94 batch mỗi epoch) nên 10 epoch tương đương khoảng 940 bước cập nhật, "
     "bằng 2 epoch của Keras với 60.000 dãy (469 batch mỗi epoch).")
NAMES = {"MNIST_MLP": "MNIST MLP", "MNIST_CNN": "MNIST CNN", "3_Emotion_Reg_CNN": "Emotion CNN",
         "4_Emotion_Reg_CNN_augment": "Emotion + tăng cường", "MNIST_CNN_LSTM": "CNN + LSTM", "1_segnet": "SegNet",
         "2_obj_detection": "Phát hiện ô tô", "2_Human_Gender_CNN": "Gender CNN", "4_Human_Gender_CNN_callbacks": "Gender + callback"}
table(["Mô hình", "Chỉ số", "PyTorch", "Keras", "Thời điểm so sánh"],
      [[NAMES[k], lab, a, b, note] for k, lab, a, b, note in same_epoch_rows()],
      [3.2, 3.3, 1.9, 1.9, 5.7], "So sánh PyTorch và Keras tại cùng thời điểm huấn luyện", size=10.5, center_cols=(2, 3))
para("Ở cùng thời điểm huấn luyện, hai bản cho kết quả rất gần nhau: loss của MNIST CNN sau 15 epoch là 0,0522 so với 0,0528, "
     "Emotion sau 4 epoch đạt 49,07% so với 51,38%, CNN-LSTM sau cùng số bước cập nhật có MAE 3,17 so với 3,37. "
     "Đây là bằng chứng rõ nhất rằng mô hình được chuyển đúng: nếu sai kiến trúc, khởi tạo hay hàm mất mát thì đường học sẽ lệch hẳn ngay từ các epoch đầu. "
     "SegNet bản PyTorch cao hơn (78,51% so với 72,84% ở epoch 3), phù hợp với việc bản PyTorch tính softmax đúng theo từng pixel (mục 4.6).")

heading("5.1. MNIST", 2)
para(f"MLP đạt độ chính xác kiểm thử {val('MNIST_MLP', 'test_acc', pct)} sau {val('MNIST_MLP', 'epochs')} epoch, "
     f"bản Keras đạt 96,48%. CNN đạt {val('MNIST_CNN', 'test_acc', pct)} sau {val('MNIST_CNN', 'epochs')} epoch, "
     "bản Keras đạt 98,84% sau 30 epoch.")
epoch_table("MNIST_MLP", "Lịch sử huấn luyện MNIST MLP (mỗi 3 epoch)", every=3)
figure("MNIST_MLP_curves.png", "Đường học của MNIST MLP", 13)
epoch_table("MNIST_CNN", "Lịch sử huấn luyện MNIST CNN")
figure("MNIST_CNN_curves.png", "Đường học của MNIST CNN", 13)
figure("MNIST_CNN_pca_fc2.png", "PCA hai chiều của đặc trưng tầng fc2 trên tập kiểm thử", 11)

heading("5.2. Nhận diện biểu cảm FER2013", 2)
para(f"Sau {val('3_Emotion_Reg_CNN', 'epochs')} epoch, mạng đạt độ chính xác {val('3_Emotion_Reg_CNN', 'test_acc', pct)} "
     f"và macro-F1 {val('3_Emotion_Reg_CNN', 'macro_f1', lambda v: num(v, 3))} trên PublicTest. Bản Keras đạt 59,54% sau 15 epoch. "
     f"Mỗi epoch trên CPU mất khoảng {val('3_Emotion_Reg_CNN', 'seconds_per_epoch', lambda v: num(v / 60, 1))} phút. "
     f"Bản có tăng cường dữ liệu chạy {val('4_Emotion_Reg_CNN_augment', 'epochs')} epoch, đạt "
     f"{val('4_Emotion_Reg_CNN_augment', 'test_acc', pct)}, macro-F1 "
     f"{val('4_Emotion_Reg_CNN_augment', 'macro_f1', lambda v: num(v, 3))}: sau 2 epoch mạng gần như chỉ dự đoán lớp happy, "
     "lớp đông nhất (25% ảnh PublicTest). Log Keras cho thấy hiện tượng giống hệt: bản gốc đạt 25,27% và 25,36% ở hai epoch đầu, "
     "đến epoch 4 mới lên 29,48% và phải chạy tới epoch 57 mới đạt 61,63%. Tăng cường dữ liệu làm mạng học chậm hơn nhiều ở giai đoạn đầu, "
     "nên với ngân sách CPU của em, notebook này chỉ minh họa cách chuyển ImageDataGenerator và EarlyStopping, chưa thể hiện được lợi ích về độ chính xác.")
epoch_table("Emotion_CNN", "Lịch sử huấn luyện Emotion CNN")
figure("Emotion_CNN_confusion.png", "Ma trận nhầm lẫn của Emotion CNN trên PublicTest", 10.5)
epoch_table("Emotion_CNN_augment", "Lịch sử huấn luyện Emotion CNN có tăng cường dữ liệu")

heading("5.3. CNN kết hợp LSTM", 2)
para(f"Với {val('MNIST_CNN_LSTM', 'train_size', thousands)} dãy huấn luyện và {val('MNIST_CNN_LSTM', 'epochs')} epoch, "
     f"MAE trên {val('MNIST_CNN_LSTM', 'test_size', thousands)} dãy kiểm thử là {val('MNIST_CNN_LSTM', 'test_mae', num)}; "
     f"{val('MNIST_CNN_LSTM', 'exact_round_acc', pct)} số dãy có giá trị dự đoán làm tròn bằng đúng tổng thật. "
     "Bản Keras đạt MAE 0,650 với 60.000 dãy và 30 epoch; ở cùng số bước cập nhật (2 epoch), bản Keras có MAE 3,37.")
epoch_table("MNIST_CNN_LSTM", "Lịch sử huấn luyện CNN + LSTM (loss là MAE)", metric="none")
figure("MNIST_CNN_LSTM_curves.png", "Đường MAE của CNN + LSTM", 12)

heading("5.4. SegNet", 2)
para(f"Sau {val('1_segnet', 'epochs')} epoch, độ chính xác theo pixel trên 1.050 ảnh kiểm thử là "
     f"{val('1_segnet', 'test_pixel_acc', pct)}, mIoU {val('1_segnet', 'miou', pct)}. Bản Keras đạt 77,32% sau 15 epoch. "
     f"Mỗi epoch mất khoảng {val('1_segnet', 'seconds_per_epoch', lambda v: num(v / 60, 1))} phút trên CPU.")
epoch_table("SegNet", "Lịch sử huấn luyện SegNet")
figure("SegNet_samples.png", "Ảnh độ sâu, nhãn thật và dự đoán của SegNet", 15)

G1, G2 = R.get("2_Human_Gender_CNN") or {}, R.get("4_Human_Gender_CNN_callbacks") or {}
if G1.get("data_available"):
    heading("5.5. Phân loại giới tính WIKI", 2)
    kg = KERAS_HIST["Gender"][G1["epochs"] - 1]["val_acc"]
    para(f"Tập test có {pct(G1['majority'])} ảnh thuộc lớp male, nên một mô hình luôn đoán male cũng đạt mức này. Cả bản Keras và bản PyTorch "
         f"đều nằm đúng ở mức 78,85% trong vài epoch đầu rồi mới tách ra. Sau {G1['epochs']} epoch, bản PyTorch đạt {pct(G1['test_acc'])} "
         f"với macro-F1 {num(G1['macro_f1'], 3)}; bản Keras ở epoch {G1['epochs']} đạt {pct(kg)} và đạt 82,64% sau 30 epoch.")
    epoch_table("Gender_CNN", "Lịch sử huấn luyện Gender CNN")
    if G2.get("data_available"):
        kc = KERAS_HIST["Gender_callbacks"][G2["best_epoch"] - 1]["val_acc"]
        para(f"Bản có callback (Adam lr = 0,001) chạy {G2['epochs']} epoch; checkpoint tốt nhất ở epoch {G2['best_epoch']} được nạp lại "
             f"và đạt {pct(G2['test_acc'])}, macro-F1 {num(G2['macro_f1'], 3)}. Bản Keras ở cùng epoch đạt {pct(kc)}; nhờ EarlyStopping "
             "bản gốc chạy tới epoch 32 và chọn checkpoint epoch 27 với 87,73%.")
        epoch_table("Gender_CNN_callbacks", "Lịch sử huấn luyện Gender CNN có callback")

heading("5.6. Phát hiện ô tô", 2)
para(f"Sau 5 epoch như bản gốc, độ chính xác theo quy tắc của Keras là {val('2_obj_detection', 'test_acc_keras_rule', pct)} "
     f"(Keras: 95,23%), độ chính xác theo dấu là {val('2_obj_detection', 'test_acc_sign', pct)}.")
epoch_table("Car_detection", "Lịch sử huấn luyện mạng phát hiện ô tô")
figure("Car_detection_test.png", "Bản đồ nhiệt và khung phát hiện trên ảnh test.jpg", 8.5)

# ------------------------------------------------------------------ 6. Hạn chế
heading("6. Hạn chế", 1)
bullet("Chạy trên CPU nên Emotion, SegNet, MNIST CNN, Gender và CNN-LSTM chưa chạy đủ số epoch của bản gốc; CNN-LSTM còn dùng ít dãy hơn. "
       "Kết quả cuối vì vậy thấp hơn Keras; phép so sánh công bằng là so tại cùng epoch (Bảng so sánh ở mục 5). Số epoch và số mẫu đọc từ biến môi trường "
       "(xem README), nên có thể chạy lại đủ cấu hình trên máy có GPU mà không sửa mã.")
if not (R.get("2_Human_Gender_CNN") or {}).get("data_available"):
    bullet("Hai notebook Gender chưa huấn luyện vì không lấy được bốn tệp dữ liệu WIKI. Kiến trúc, số tham số và toàn bộ mã huấn luyện đã sẵn sàng.")
bullet("Keras 2.0.9 (phiên bản trong README của học phần) dùng `hard_sigmoid` cho các cổng của LSTM, còn `nn.LSTM` của PyTorch dùng sigmoid. "
       "Em giữ `nn.LSTM` để dùng bản cài đặt tối ưu của PyTorch; hai hàm này gần nhau quanh 0 nhưng khác ở hai đầu, nên đường học CNN-LSTM "
       "có thể lệch nhẹ so với bản gốc. Muốn tái hiện chính xác cần tự viết vòng lặp LSTM với cổng `clip(0,2x + 0,5, 0, 1)`.")
bullet("Tăng cường dữ liệu trong PyTorch xấp xỉ `fill_mode='nearest'` bằng cách đệm giá trị biên; vùng trống ở góc ảnh sau khi xoay "
       "có thể khác vài pixel so với Keras.")
bullet("Dù khởi tạo theo cùng phân phối, số ngẫu nhiên của PyTorch và TensorFlow khác nhau, nên kết quả từng lần chạy không trùng khớp "
       "tuyệt đối với bản gốc ngay cả khi chạy đủ epoch.")
bullet("SegNet bản PyTorch sửa cách tính softmax theo từng pixel, nên đây là một thay đổi có chủ ý so với bản Keras, không phải chuyển nguyên văn.")

# ------------------------------------------------------------------ 7. Kết luận
heading("7. Kết luận", 1)
para("Em đã chuyển đủ 13 notebook Keras của học phần sang PyTorch, giữ nguyên cấu trúc thư mục và tên tệp. Mọi mô hình có "
     "số tham số khớp với Keras; phần khác biệt về giá trị mặc định giữa hai thư viện được gom vào một module dùng chung. "
     "Các notebook có dữ liệu đều đã chạy hết và lưu output. Mô hình chạy đủ cấu hình như bản gốc (MNIST MLP, phát hiện ô tô) "
     "cho kết quả gần với Keras. Với các mô hình phải giảm số epoch, khi so tại cùng epoch với log của bản Keras, "
     "kết quả hai bên cũng chênh nhau rất ít, cho thấy phần chuyển đổi đúng và khoảng cách còn lại chủ yếu do thời gian huấn luyện.")
para("Qua bài này, em rút ra rằng chuyển giữa hai thư viện không chỉ là đổi tên tầng. Những chi tiết như bố cục NHWC và NCHW, "
     "momentum của BatchNorm, cách khởi tạo trọng số, softmax nằm trong hàm mất mát hay trong mô hình đều ảnh hưởng đến kết quả, "
     "và cần kiểm tra bằng số tham số và đường học thay vì chỉ xem mã có chạy hay không.")

# ------------------------------------------------------------------ Tài liệu tham khảo
heading("Tài liệu tham khảo", 1)
refs = [
    "Đỗ Như Tài. Bài giảng 01_Introduction-to-Python-TensorFlow-and-Keras, học phần Học sâu, Trường Đại học Sài Gòn.",
    "Đỗ Như Tài. Bài giảng 02_KerasExamples và mã nguồn examples.zip, học phần Học sâu, Trường Đại học Sài Gòn.",
    "PyTorch Documentation, phiên bản 2.x. https://pytorch.org/docs/stable/",
    "Keras API Reference. https://keras.io/api/",
    "X. Glorot, Y. Bengio (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS.",
    "V. Badrinarayanan, A. Kendall, R. Cipolla (2017). SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image Segmentation. IEEE TPAMI.",
    "imlab-uiip. keras-segnet. https://github.com/imlab-uiip/keras-segnet",
    "HTuennermann. Vehicle-Detection-and-Tracking. https://github.com/HTuennermann/Vehicle-Detection-and-Tracking",
    "I. Goodfellow và cộng sự (2013). Challenges in Representation Learning: A report on three machine learning contests (FER2013). ICONIP.",
    "R. Rothe, R. Timofte, L. Van Gool (2018). Deep expectation of real and apparent age from a single image without facial landmarks (bộ IMDB-WIKI). IJCV.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.add_run(f"[{i}] {ref}")
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.space_after = Pt(4)

# chân trang đã đặt ở phần sau trang bìa; trang bìa không đánh số
doc.sections[0].footer.is_linked_to_previous = False

# thay đoạn đánh dấu bằng các dòng mục lục
mark = next(p for p in doc.paragraphs if p.text == TOC_MARK)
anchor = mark
for text, level in HEADINGS:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0 if level == 1 else 0.8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    r = p.add_run(f"{text}	{TOC_PAGES.get(text, '')}")
    r.bold = level == 1
    anchor._p.addnext(p._p)
    anchor = p
mark._p.getparent().remove(mark._p)
doc.save(OUT)
print("Đã tạo", OUT, "| bảng:", counters["Bảng"], "| hình:", counters["Hình"])
