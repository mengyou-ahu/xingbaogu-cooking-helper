"""下载作物与花卉图标。"""
import json, os, urllib.request

CATALOG = r"F:\CookPetit\data\原始_catalog.json"
BASE = "https://api.486000.xyz/static"
d = json.load(open(CATALOG, encoding="utf-8"))


def fetch(path, dest):
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return "skip"
    try:
        with urllib.request.urlopen(BASE + path, timeout=15) as r:
            open(dest, "wb").write(r.read())
        return "ok"
    except Exception as e:
        return f"fail {e}"


def dump(section, outdir, name_getter):
    os.makedirs(outdir, exist_ok=True)
    assets = section["icons"]["assets"]
    man = {}
    ok = fail = skip = 0
    for key, entry in assets.items():
        fn = f"{key}.png"
        st = fetch(entry["path"], os.path.join(outdir, fn))
        ok += st == "ok"; skip += st == "skip"; fail += st.startswith("fail")
        if st.startswith("fail"):
            print("!!", key, st)
            continue
        man[key] = {"file": fn, **name_getter(key)}
    json.dump(man, open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"{outdir}: ok={ok} skip={skip} fail={fail} total={len(man)}")


# 作物：data 里每项有 ingredientId / names / fruits
crops = d["crops"]
crop_names = {}
for c in crops["data"]:
    iid = c.get("ingredientId")
    zh = (c.get("names") or {}).get("zh-CN")
    for f in c.get("fruits") or []:
        crop_names[str(f.get("itemId"))] = {
            "name": f"{zh}（{f.get('tier')}）",
            "ingredient": iid,
            "tier": f.get("tier"),
        }
dump(crops, r"F:\CookPetit\templates\crops", lambda k: crop_names.get(k, {}))

# 花卉：assets key 是花色 slug，icons.flowers 映射 variant->slug
flowers = d["flowers"]
flower_names = {}
for v_key, slug in (flowers["icons"].get("flowers") or {}).items():
    flower_names[slug] = {"name": v_key, "variant": v_key}
dump(flowers, r"F:\CookPetit\templates\flowers", lambda k: flower_names.get(k, {}))
