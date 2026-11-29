# Xuất báo cáo .docx sang PDF bằng Microsoft Word.
# Trên máy này, Word bị treo khi xuất PDF tới đường dẫn có dấu cách, nên xử lý bản sao trong thư mục tạm (đường dẫn 8.3) rồi chép về.
$root = Split-Path -Parent $PSScriptRoot
$name = "BaoCao_BTL03_Keras_sang_PyTorch"
$fso = New-Object -ComObject Scripting.FileSystemObject
$tmp = Join-Path $fso.GetFolder($env:TEMP).ShortPath ("btl03_" + (Get-Date -Format "HHmmss"))
New-Item -ItemType Directory -Force $tmp | Out-Null
Copy-Item (Join-Path $root "$name.docx") "$tmp\r.docx" -Force
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$d = $w.Documents.Open("$tmp\r.docx")
$d.ExportAsFixedFormat("$tmp\r.pdf", 17)
$n = $d.ComputeStatistics(2)
$d.Close($false); $w.Quit()
Copy-Item "$tmp\r.pdf" (Join-Path $root "$name.pdf") -Force
"Đã xuất PDF, $n trang"