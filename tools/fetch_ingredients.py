"""下载食材图标（base / purple / gold 三种品质）。"""
import json, os, urllib.request

CATALOG = r"F:\CookPetit\data\原始_catalog.json"
BASE = "https://api.486000.xyz/static"
OUT = r"F:\CookPetit\templates\ingredients"

cat = json.load(open(CATALOG, encoding="utf-8"))["recipes"]
icons = cat["icons"]
assets = icons["assets"]

def fetch(path, dest):
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return "skip"
    try:
        with urllib.request.urlopen(BASE + path, timeout=20) as r:
            open(dest, "wb").write(r.read())
        return "ok"
    except Exception as e:
        return f"fail {e}"

manifest = {}
ok = fail = skip = 0
for iid, variants in icons["ingredients"].items():
    manifest[iid] = {}
    for quality, key in variants.items():
        entry = assets.get(key)
        if not entry:
            continue
        d = os.path.join(OUT, quality)
        os.makedirs(d, exist_ok=True)
        fn = key.replace("local-", "") + ".png"
        st = fetch(entry["path"], os.path.join(d, fn))
        ok += st == "ok"; skip += st == "skip"; fail += st.startswith("fail")
        manifest[iid][quality] = {"file": fn}

json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"ok={ok} skip={skip} fail={fail} categories={len(manifest)}")
