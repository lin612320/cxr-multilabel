# 门卫写法规范（GATE RULES）

> 起因：2026-10-25 ~ 10-26 连续三次因为「门卫脚本本身」把好实验挡在门外，
> 三次都不是实验有问题，都是我的检查写错了。这份文档是为了不再有第四次。

## 一、铁律：门卫只验语义，不验字面出现次数

**禁止**用裸子串计数当判据：

```bash
# ❌ 全部是错的（都踩过）
grep -c "no_prob"        scripts/x.py        # 期望 2，实际 4（len()/sorted() 也算）
grep -c "convnext_large" .../l01.yaml        # 期望 1，实际 4（注释里写了三次）
grep -qF "$pat" file                         # pattern 以 -- 开头时 grep 当选项，rc=2
```

理由：注释、变量名在表达式里被多次引用（`len(no_prob)`、`sorted(no_prob)`）、
字符串拼接折行 —— 任何一个都会让计数漂移，而**语义其实是对的**。

## 二、正确写法

### 2.1 YAML 配置：锚定整行 + 唯一性

```bash
gate_yaml_key() {   # $1=文件 $2=键 $3=期望值
  local f="$1" k="$2" want="$3" got
  got=$(grep -c "^${k}: ${want}$" "$f" || true)
  if [ "$got" != "1" ]; then
    echo "[FAIL] $f 里 '^$k: $want$' 命中 $got 行（应为 1）"; return 1
  fi
  echo "[OK] $f: $k = $want"
}
gate_yaml_key "$L01" model convnext_large
```

比「全文出现 1 次」更严：注释里写一句 `model: convnext_large` 也会被拒。

### 2.2 两份 config 的对比：用 yaml 解析，不用 diff 文本

```bash
"$PY" - <<'EOF'
import yaml, sys
a = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
b = yaml.safe_load(open(sys.argv[2], encoding="utf-8"))
d = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
print("diff keys:", list(d)); print(d)
assert list(d) == ["model"], "两份配置不止差 model，停下"
EOF
```

文本 `diff` 会因为注释、空行、键顺序产生噪声，判据应该是**解析后的键值集合**。

### 2.3 Python 脚本能力：验行为，不验字面

```bash
# ✅ 能 import、能跑 --help、能识别关键字参数
"$PY" scripts/pick_latency_aware.py --help | grep -q "exclude" && echo EXCL_OK
"$PY" scripts/pick_latency_aware.py --help >/dev/null 2>&1 || { echo "[FAIL] 跑不起来"; exit 4; }
```

### 2.4 数据结构：断言语义，不数字数

```bash
"$PY" -c "
import json,sys
d=json.load(open('$J'))
assert d['chosen']['auc'] > 0.82, d['chosen']['auc']
print('OK auc', d['chosen']['auc'])
"
```

## 三、每一条门卫都必须能回答两个问题

1. **它在防什么？** 写一行注释说清楚被防的那个具体事故。
2. **它误报时会怎样？** 如果一个正确的实验能被它挡住，那这条门卫写错了，
   不是实验错了 —— 先修门卫，不要为了过门卫去改实验条件。

## 四、rc 约定

- 门卫失败 → `exit 4`（与「数据缺失 2」「哈希不符 11」区分开，便于快速定位）
- `set -euo pipefail` 下用 `if` 判、不要用 `&&` 串联（`a && b` 在 rc≠0 时会整脚本退出）
- `grep -c` 在无命中时 rc=1，**必须 `|| true`**，否则被 pipefail 判死
- 命令替换里出现 `grep` 同样要 `|| true`

## 五、已知案例（别再犯）

| 日期 | 错误门卫 | 实际 | 真值 | 后果 |
|---|---|---|---|---|
| 10-22 | `grep -qF "$pat"`，pat 以 `--` 开头 | rc=2 | pattern 正常 | 整批 0 提交 |
| 10-25 | `grep -c "no_prob"` 期望 2 | 4 | 语义正确 | 作业 114446 空跑 |
| 10-26 | `grep -c "convnext_large"` 期望 1 | 4 | 语义正确 | 作业 115121 空跑 |

## 六、门卫只准看「已落盘的产物」，不准看运行中日志的中间行

2026-10-26 第四次事故：我让门卫 `grep "ViT 位置编码插值 401 tokens" "a03 的 train.log"`。
但 train.py 打那行是在 `build_model` 里，而数据集摘要在 `build_datasets` 之后、
`build_model` 之前 —— 门卫在进程刚输出摘要时就去 grep，那一刻那行**还没被打印**。
结果：a03 被误判失败，整批中途退出，白烧 21 分钟 GPU。

正确做法：
- 只判「文件存不存在、字段全不全」：`[ -f results/.../metrics.json ]` + `json.load` 断言
- 或等进程 exit code 为 0 之后再检查它的日志
- **禁止**在后台进程还在跑的时候 grep 它的日志来判断它「有没有做到某事」
