"""Chạy lần lượt các notebook và lưu kết quả (output) ngay trong tệp .ipynb.

Ví dụ: python tools/run_notebooks.py 4 "1. MLP/MNIST_MLP.ipynb" "2. CNN + MLP/1_MNIST_CNN.ipynb"
Tham số đầu là số luồng CPU cho PyTorch.
"""
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
threads = sys.argv[1]
os.environ["BTL03_THREADS"] = threads
os.environ["OMP_NUM_THREADS"] = threads
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
for rel in sys.argv[2:]:
    path = ROOT / "notebooks" / rel
    nb = nbformat.read(path, as_version=4)
    t0 = time.time()
    print(time.strftime("%H:%M:%S"), "BẮT ĐẦU", rel, flush=True)
    client = NotebookClient(nb, timeout=None, startup_timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    try:
        client.execute()
        status = "XONG"
    except Exception as e:  # vẫn lưu notebook để xem ô bị lỗi
        status = f"LỖI: {type(e).__name__}: {str(e)[-800:]}"
    nbformat.write(nb, path)
    print(time.strftime("%H:%M:%S"), status, rel, f"({(time.time() - t0) / 60:.1f} phút)", flush=True)
