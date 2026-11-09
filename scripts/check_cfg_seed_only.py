"""校验 G4 / G5 与 G1 的配置「只差 seed 一行」（GATE_RULES 第十条：不许只写在注释里）。

比较的是 **key: value 语义**（去 BOM、去行内注释、去空行），不是字面行 ——
否则「pretrained: false 后面多写了一段注释」这种无害差异也会被算成变量。
"""
from pathlib import Path


def kv(path: str) -> dict:
    d = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        d[k.strip()] = v.split("#")[0].strip()
    return d


base_p = "configs/in22k_s_512_25ep.yaml"
base = kv(base_p)
print(f"{base_p}: {len(base)} 个键  seed={base.get('seed')}")

ok = True
for p in ("configs/in22k_s_512_25ep_s123.yaml",
          "configs/in22k_s_512_25ep_s777.yaml",
          "configs/in22k_s_512_25ep_s7.yaml"):
    o = kv(p)
    only_a = {k: base[k] for k in base.keys() - o.keys()}
    only_b = {k: o[k] for k in o.keys() - base.keys()}
    changed = {k: (base[k], o[k]) for k in base.keys() & o.keys() if base[k] != o[k]}
    verdict = "OK" if (not only_a and not only_b and set(changed) == {"seed"}) else "FAIL"
    if verdict == "FAIL":
        ok = False
    print(f"[{verdict}] {p}")
    print(f"        seed = {o.get('seed')}（基线 {base.get('seed')}）; "
          f"唯一差异 = {list(changed)}")
    if only_a:
        print(f"        缺键: {only_a}")
    if only_b:
        print(f"        多键: {only_b}")

raise SystemExit(0 if ok else 1)
