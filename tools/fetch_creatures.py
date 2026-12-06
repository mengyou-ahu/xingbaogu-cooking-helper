"""下载生物图鉴图标（鱼/海岸/虫），供背包识别用。"""
import json, os, urllib.request

CATALOG = r"F:\CookPetit\data\原始_catalog.json"
BASE = "https://api.486000.xyz/static"
OUT = r"F:\CookPetit\templates\creatures"

d = json.load(open(CATALOG, encoding="utf-8"))
sec = d["creatures"]
items = sec["data"]["creatures"]
assets = sec["icons"]["assets"]

os.makedirs(OUT, exist_ok=True)
manifest = {}
ok = fail = skip = 0
for c in items:
    cid = str(c["id"])
    entry = assets.get(cid)
    if not entry:
        fail += 1
        continue
    fn = f"{cid}.png"
    dest = os.path.join(OUT, fn)
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        skip += 1
    else:
        try:
            with urllib.request.urlopen(BASE + entry["path"], timeout=15) as r:
                open(dest, "wb").write(r.read())
            ok += 1
        except Exception as e:
            fail += 1
            print("!!", cid, e)
            continue
    manifest[cid] = {
        "file": fn,
        "name": (c.get("names") or {}).get("zh-CN"),
        "kind": c.get("kind"),
        "habitat": c.get("habitat"),
        "price": c.get("price"),
    }

json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"ok={ok} skip={skip} fail={fail} total={len(manifest)}")
