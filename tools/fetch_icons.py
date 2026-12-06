"""从星布谷地手册 CDN 下载菜品/厨具图标到 templates/。"""
import json, os, urllib.request

CATALOG = r"F:\CookPetit\data\原始_catalog.json"
BASE = "https://api.486000.xyz/static"
OUT = r"F:\CookPetit\templates"

cat = json.load(open(CATALOG, encoding="utf-8"))["recipes"]
icons = cat["icons"]
assets = icons["assets"]

def fetch(path, dest):
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return "skip"
    try:
        with urllib.request.urlopen(BASE + path, timeout=20) as r:
            data = r.read()
        open(dest, "wb").write(data)
        return "ok"
    except Exception as e:
        return f"fail {e}"

os.makedirs(os.path.join(OUT, "recipes"), exist_ok=True)
os.makedirs(os.path.join(OUT, "utensils"), exist_ok=True)

manifest = {"recipes": {}, "utensils": {}}
ok = fail = skip = 0

for rid, key in icons["recipes"].items():
    entry = assets.get(key)
    if not entry:
        continue
    fn = key.replace("local-", "") + ".png"
    st = fetch(entry["path"], os.path.join(OUT, "recipes", fn))
    ok += st == "ok"; skip += st == "skip"; fail += st.startswith("fail")
    manifest["recipes"][rid] = {"file": fn, "name": None}

names = {r["id"]: r["name"] for r in cat["recipes"]}
for rid, item in manifest["recipes"].items():
    item["name"] = names.get(rid)

for uid, key in icons["utensils"].items():
    entry = assets.get(key)
    if not entry:
        continue
    fn = key.replace("local-", "") + ".png"
    st = fetch(entry["path"], os.path.join(OUT, "utensils", fn))
    ok += st == "ok"; skip += st == "skip"
    manifest["utensils"][uid] = {"file": fn}

json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"ok={ok} skip={skip} fail={fail}")
