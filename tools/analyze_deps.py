"""在「完整副本」上分析真实依赖，输出必须保留的模块清单。

不能在已经删过的目录上分析 —— 删掉的文件找不到，就会被误判成"不需要"。
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

SRC_MP = Path("F:/CookPetit/_full_mp/mp")      # 完整备份里的 mp/
PROJ = Path(r"F:\CookPetit")
SEARCH = [PROJ, SRC_MP, SRC_MP.parent]


def resolve(name: str, base: Path | None = None) -> Path | None:
    parts = [x for x in name.split(".") if x]
    cands = ([base] if base else []) + SEARCH
    for b in cands:
        if b is None:
            continue
        p = b
        for x in parts:
            p = p / x
        for c in (p.with_suffix(".py"), p / "__init__.py"):
            if c.is_file():
                return c.resolve()
    return None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    seen: set[Path] = set()
    stack: list[Path] = [PROJ / "cook_main.py"]

    while stack:
        f = stack.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except Exception:
            continue

        # 当前文件在"完整副本"里对应的目录（用于解析相对导入）
        try:
            rel = f.relative_to(PROJ)
            mirror_dir = (SRC_MP.parent / rel).parent
        except ValueError:
            mirror_dir = f.parent

        for node in ast.walk(tree):
            items: list[tuple[Path | None, str]] = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    base = mirror_dir
                    for _ in range(node.level - 1):
                        base = base.parent
                    if node.module:
                        items.append((base, node.module))
                    for a in node.names:
                        items.append((base, a.name))
                elif node.module:
                    items.append((None, node.module))
                    for a in node.names:
                        items.append((None, node.module + "." + a.name))
            elif isinstance(node, ast.Import):
                for a in node.names:
                    items.append((None, a.name))
            for base, mod in items:
                if not mod:
                    continue
                r = resolve(mod, base)
                if r:
                    stack.append(r)

    keep: list[str] = []
    for p in sorted(seen):
        s = str(p)
        if s.startswith(str(SRC_MP)):
            keep.append("mp/" + str(p.relative_to(SRC_MP)).replace("\\", "/"))
        else:
            keep.append(str(p.relative_to(PROJ)).replace("\\", "/"))

    print(f"必须保留 {len(keep)} 个：")
    for k in keep:
        print("  ", k)

    # 对比：mp 里哪些没进去
    all_mp = sorted(str(p.relative_to(SRC_MP)).replace("\\", "/")
                    for p in SRC_MP.rglob("*.py"))
    keep_mp = {k[len("mp/"):] for k in keep if k.startswith("mp/")}
    unused = [a for a in all_mp if a not in keep_mp]
    print()
    print(f"可以移走 {len(unused)} 个：")
    for u in unused:
        print("  ", u)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
