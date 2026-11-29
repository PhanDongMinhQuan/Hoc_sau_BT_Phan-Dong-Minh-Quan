"""Đóng gói bài nộp BTL03 (không kèm data/, checkpoints/ và tmp/ vì dung lượng lớn)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "BTL03_KerasSangPyTorch_PhanDongMinhQuan_3123580038"
OUT = ROOT.parent / f"{NAME}.zip"

FILES = ["BaoCao_BTL03_Keras_sang_PyTorch.docx", "BaoCao_BTL03_Keras_sang_PyTorch.pdf",
         "BTL03_Ke_hoach_va_Nhat_ky.xlsx", "README.md", "requirements.txt"]
DIRS = ["notebooks", "src", "tools", "logs", "results", "figures"]
SKIP = {"__pycache__", ".ipynb_checkpoints"}

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(ROOT / f, f"{NAME}/{f}")
    for d in DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and not (SKIP & set(p.parts)):
                z.write(p, f"{NAME}/{p.relative_to(ROOT).as_posix()}")
    z.writestr(f"{NAME}/data/README.txt",
               "Thư mục dữ liệu không nộp kèm vì dung lượng lớn. Xem mục Dữ liệu trong README.md để tải.\n")
print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
