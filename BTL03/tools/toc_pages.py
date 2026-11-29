"""Đọc bản PDF của báo cáo, tìm trang chứa từng tiêu đề và ghi ra toc_pages.json cho make_report.py."""
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
pdf = ROOT / "BaoCao_BTL03_Keras_sang_PyTorch.pdf"
src = (ROOT / "tools" / "make_report.py").read_text(encoding="utf-8")
heads = re.findall(r'heading\("([^"]*)", \d\)', src)
norm = lambda t: re.sub(r"\s+", " ", t).strip()
pages = [norm(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
out, start = {}, 2   # bỏ qua trang bìa và trang mục lục
for h in heads:
    for i in range(start, len(pages)):
        if norm(h) in pages[i]:
            out[h] = i + 1
            start = i
            break
    else:
        print("Không tìm thấy:", h, file=sys.stderr)
(ROOT / "tools" / "toc_pages.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(out), "/", len(heads), "tiêu đề")
