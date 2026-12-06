#!/bin/bash
# 重新打完整运行包（改了源码之后跑这个；用 bash 是因为 PowerShell 读 .ps1 会把中文文件名读乱）
set -e
cd /f/CookPetit
rm -rf build dist 星布谷地烹饪助手.spec

"E:/python/python.exe" -m PyInstaller --onedir --windowed --name "星布谷地烹饪助手" \
  --icon "F:/CookPetit/app.ico" --collect-all customtkinter --noconfirm cook_panel.py >/dev/null

cd "dist/星布谷地烹饪助手"
cp -r ../../runtime ../../data ../../templates ../../mp ../../cookpetit \
      ../../cook_main.py ../../README.md ../../使用说明.txt ../../LICENSE ../../mp/LICENSE.MaaPetit .

rm -rf data/train/icons data/train/*.pth \
       runtime/python/Lib/site-packages/scipy runtime/python/Lib/site-packages/scipy.libs
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

cd .. && python - <<'PY'
import zipfile, os
root = r"F:\CookPetit\dist\星布谷地烹饪助手"
out  = r"F:\CookPetit\dist\星布谷地烹饪助手.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            z.write(p, os.path.join("星布谷地烹饪助手", os.path.relpath(p, root))); n += 1
print(f"打包完成：{n} 个文件，{os.path.getsize(out)/1048576:.1f} MB")
PY
