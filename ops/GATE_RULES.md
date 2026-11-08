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

## 七、自测的对拍必须有外部独立参照，不能两边都是自己写的

2026-10-27 第五次事故，也是最严重的一次 —— 它让前面所有检查同时失效。

`scripts/fuse_search.py` 的 `_rankdata()` 把「按名次排好的组号」写成了 gather
而不是 scatter：

```python
dense = obs.cumsum()[order]        # ❌ 取，不是散
dense[order] = obs.cumsum()        # ✅ 按 order 散回原下标
```

`x = [3,1,2]` 返回 `[2,3,1]` 而不是 `[3,1,2]`，`auc()` 跟着全错。服务器上门卫
验收点 1 得到 **0.49713**（期望 0.81514），当场拦下，整批停住，没烧 GPU。

问题在于**我本地的冒烟测试全绿**。为什么：

| 我写的检查 | 为什么没抓到这个 bug |
|---|---|
| SOS DP 对拍暴力枚举 | 暴力端也用同一个 `F.auc`，两边错得一模一样 |
| 「精确搜索 = 暴力最优」 | 同上，暴力端也用 `auc_pairwise`→`F.auc` 链 |
| 「rank 平均 ≠ prob 平均排序」 | 用的是同一个错函数，只要能不同就算过 |
| 合成数据端到端 | 只看「有没有输出、行数对不对」，从不验数值 |
| 硬编码 `[10,20,20,30]` | 这组输入已排序，argsort 是恒等排列，gather 与 scatter 恰好相同 |

**铁律：**

1. 每一条**数值**断言，对端必须是**外部独立实现**：手写定义、`scipy.stats.rankdata`、
   `sklearn.metrics.roc_auc_score`。不许出现「对拍两侧都是我写的代码」。
2. AUC 的参照实现用**逐对定义**（枚举所有正负对，平局记 0.5），它不用秩、不用任何库，
   是唯一不可能跟被测函数同源的东西。
3. 硬编码已知值里**必须包含「输入已排序」这一组** —— 排序输入下 `argsort` 是恒等，
   正是 gather/scatter 唯一的重合点，也是这类 bug 的唯一藏身处。
4. 端到端测试只证明「能跑通」，**永远不能证明「算得对」**。两者必须分开写。
5. 任何新写的核心数值函数，先在**服务器上**跑一次真实数据的最小复现
   （哪怕只有一行），再谈批量。本地合成数据是必要条件，不是充分条件。

## 八、跑之前先问「这个作业拿得到几张卡」

2026-10-27：`run_all.sh` 设计成 f01~f04 四份 fold 各占一卡并行
（`CUDA_VISIBLE_DEVICES=0..3`），但账号 `qos_stu_default` 的
`MaxTRESPU = gres/gpu=1, cpu=4`，`sbatch --gres=gpu:4` 直接被
`QOSMaxGRESPerUser` 拒。整段必然在训练那一步死，前面白跑。

写任何多卡作业之前，先跑一次：

```bash
sacctmgr -n show qos qos_stu_default      # 看 MaxTRESPU / MaxWall / MaxJobsPU
sbatch --test-only -p Students -N1 --gres=gpu:N -c M --mem=XG --time=H:MM:SS --wrap="hostname"
```

**`--test-only` 不占资源**，几秒钟就知道这个形状能不能提交。不要靠猜。
拿不到多卡就串行，并在脚本注释里写明「配额提上去之后怎么改回并行」。

## 九、判"东西齐不齐"要看内容，不许数文件个数

2026-10-27 第六次事故，同一天里的第二次（第五次是 `_rankdata`）。

`run_384.sh` 的缓存门卫：

```bash
# ❌ 数目录里有几个文件，要求 >= 10
NFILE=$(ls -1 "$CXR_CACHE_384" | wc -l)
if [ "$NFILE" -lt 10 ]; then exit 4; fi
```

但那个缓存格式**一共只有 4 个文件**（`images.npy` / `index.json` /
`meta.json` / `stats_train.json`）—— 连训出全部 15 个成员的 `v1_320`
也只有这 4 个。于是作业 117024 启动数秒就 `exit 4`，**白烧了黄建豪
一整圈排队 + 起作业 + 逐项核对 + 打包回传 + 写报告**。

这和第二节的 `grep -c` 是同一个病：**用"字面出现了几次"代替"语义对不对"**，
只是这次数的对象从「日志里某个词」换成了「目录里有几个文件」。

正确做法是验内容，而且**每一项都能独立说出它该等于什么**：

| 要验的 | 该怎么验 | 不能这么验 |
|---|---|---|
| 缓存完整 | `meta.n` == `index.json` 条数 == `entries_by_split` 之和 | 数目录里的文件个数 |
| npy 没截断 | `mmap.shape == (n,size,size)` 且 `文件大小 − nbytes` 是合理头长 | 看文件大小"差不多" |
| 统计量在 | `stats_*.json` 存在且 `mean/std` 非 0 | `ls stats_*` 有输出就算有 |
| 权重齐 | `metrics.json` 里 `macro_auc` 是有限数 | 只判文件存在 |

这类检查一律写成**独立脚本**（见 `ops/check_cache.py`）。好处有两个：
一是在本地就能用假数据把所有失败路径走一遍；二是它不与某一只 shell 脚本
的上下文耦合，换个批次也能直接复用。

**且：改完必须在本地测「它该报错的时候真的报错」。**
`check_cache.py` 本地测了 7 条失败路径（目录不存在 / 缺 stats / std 为 0 /
index 条数不符 / npy 被截断 / size 与期望不符 / meta 缺 n）+ 真实规模
33984×384×384 = 5,011,144,832 B 通过。**只测"好路径"等于没测。**

## 十、「只差一个变量」这种话必须机器验证，不能写在注释里就算数

第 8 次事故 / `batch_20261122_a`（q01 / q02 / q03）

三份 config 的头部都写着「与 g04 / k04 / m02 **只差 `seed` 一行**」。
实际摊开对比：

| 键 | 底座（k04，全量） | 新成员（q02） |
|---|---|---|
| seed | 42 | 7 |
| **valid_official** | **true（全量 30,344 图）** | **false（fold0，只吃 80%）** |
| **agg** | **max** | **mean** |
| grouped_batch | 无 | true |
| hflip | 无 | 0.5 |
| warmup_epochs | 2 | 1 |

变量不是 1 个，是 6 个。于是在官方 valid 上掉 0.0101 这件事**根本没法定因给 seed** ——
但当时就是按「seed 42→7 失败了」来读的，差点把一条线上 2/2 正向（+0.12 / +0.08）的
方向误判成死路。

### 规则

1. 任何写着「只差 X 一行」的 config，**必须在作业脚本里用 diff 断言**：

```bash
d=$(diff <(grep -v '^[[:space:]]*#' src.yaml) <(grep -v '^[[:space:]]*#' new.yaml) \
    | grep -c '^[<>]')
[ "$d" -eq 2 ] || { echo "[FAIL] 不止一个变量变了"; exit 4; }
```

2 行 = 一行旧值 + 一行新值，正好一个变量。

2. 还要**逐个断言关键键的值**，不能只靠 diff：
   `grep -qxF 'valid_official: true'`、`grep -qxF 'size: 320'`、`grep -qxF "seed: $3"`。

3. 「是不是全量训练」单独查 `metrics.json` 的 `train_images`（全量 = `30344`），
   **不要看 config、更不要看注释**：

```python
assert m["train_images"] == 30344, "不是全量口径，这份不能用"
```

4. 新成员进池前一律先和底座做**同口径**单模比较。口径不同（fold0 vs 全量、
   agg max vs mean）时 AUC 差值没有意义，禁止拿来下「方向成立/判死」的结论。

### 教训

注释是给未来的人看的，**不是给门卫看的**。注释可以写错，门卫不能。
凡是会影响结论的东西，都要变成可执行的断言，而不是一句说明文字。

## 十一、凡是拿 sha256 当门卫，先问「这个文件在另一台机器上字节相同吗」

第 9 次事故 / `batch_20261124_a`（作业未提交，卡在任务 0）

门卫写的是：

```bash
BASE_SHA_EXPECT="e13a0b3f17f76e26"       # 线上 77.71 上传件的前 16 位
BASE_SHA=$(sha256sum "$BASE_CSV" | awk '{print $1}')
case "$BASE_SHA" in ${BASE_SHA_EXPECT}*) ... ;; *) exit 4 ;; esac
```

在本机（Windows 检出）**通过**；在服务器（Linux 检出）**必然失败**。

| | 字节 | sha256 前 16 位 | 来源 |
|---|---|---|---|
| 上传件 `altA.csv` | 538,781 B（CRLF） | `e13a0b3f17f76e26` | 当初真正上传的那份 |
| 仓库检出（本机 Windows） | 538,781 B（CRLF） | `e13a0b3f17f76e26` | 恰好等于上传件 |
| 仓库检出（服务器 Linux） | 524,640 B（LF） | `10ecd8038cc381c3` | `.gitattributes` 归一 |

`.gitattributes` 里有 `* text=auto eol=lf`，**入库/检出时会改换行符、不改数值**。
差值 538,781 − 524,640 = 14,141 B，正好等于行数 × 1。

### 为什么这次特别恶劣

1. **本机测过，所以以为它是对的。** 本机底座恰好是 CRLF，`sha256` 一比就相等，
   测试全绿。到服务器是 LF，一分钟内 exit 4。
2. **同一个根因藏在第二个地方。** 任务 7 里 `CTRL_SHA == BASE_SHA`，控制组是工具
   写出的 CRLF、底座是 LF，于是**训练 3 小时之后才炸**。两个门卫是同一个病。
3. 这是第 4 次「门卫判据错」：`grep -c "no_prob"`、`grep -c "convnext_large"`、
   `ls | wc -l`、`sha256`。

### 规则

1. **能用语义就不用 sha。** 门卫该验的是「内容对不对」：
   行数、study 数、每 study 是否 10 类、类别 ∈[1,10]、概率 ∈[0,1]、表头。
   sha 只**打印**，不拦截。

2. 确实要比 sha 时，**先归一化换行符再比**，或者同时维护两个常量：

   ```bash
   UPLOADED_SHA="e13a0b3f...d4d8d6"      # CRLF 上传件
   UPLOADED_SHA_LF="10ecd803...51fd20"   # 归一化成 LF 之后
   ```

   判「数值是同一份」用 `raw.replace(b"\r\n", b"\n")` 之后的 sha。

3. **工具写文件的换行符必须跟随输入**，不要固定写 CRLF。
   `ops/subject_smooth.py` / `ops/force_swap.py` 现在都先 `read_eol(输入)` 再
   `csv.writer(f, lineterminator=...)`。这样 `alpha=1` 在 CRLF 和 LF 两种底座上
   都真逐字节恒等，不再依赖「恰好一样」。

4. **跨平台判据必须两种换行符各测一次。** 见 `tmp/test_gate_1124a.py`：
   拿真实底座造 CRLF 和 LF 两份，两段门卫都要 rc=0；再喂 5 种坏数据
   （概率 >1 / 少一行 / 类别 0 / 类别 11 / 表头不对 / 数值篡改）确认仍然会拦。
   **「都改成通过」和「修好」是两件事，必须同时验证。**

5. 顺带的口径纪律：同一个名字只能有一个数。
   `subject_smooth.py` 原来打印「每 subject study 数：均值 21.67」，那是**按 study
   加权**（Σk²/Σk）；按 subject 平均是 1414/136 = **10.40**。两个数都能叫这个名字，
   于是日志会误导人。现在统一打印按 subject 平均，并显式标注「非按 study 加权」。

### 教训

开发机是 Windows 检出、服务器是 Linux 检出，**字节差异是常态，不是意外**。
任何涉及字节的断言，在本机通过都不能作为通过的依据 —— 至少要在两种换行符下
各跑一次，而且要在门卫代码本身跑，不是在旁边另写一段「等价逻辑」跑。

## 十二、「键名存在」不等于「条件成立」，门卫误判的代价必须有上限

第 10 次事故 / `batch_night2_gatefail_20261108`（2026-11-08 20:40，22k 轴整条被关掉）

```bash
# ❌ 事故写法：判的是「JSON 里有 gated 这个键」
if printf '%s' "$js" | grep -qi '"gated"'; then 跳过; fi
```

HF 的 model card **无论是否 gated 都返回这个键**（`"gated": false`），于是
`convnext_small/base.fb_in22k_ft_in1k`（`gated:false` + `apache-2.0`，按第 1 条完全合规）
被判成「含 gated 标记」。后果不是一条日志，而是整条轴消失：

1. 门卫先 `return 1` → `fetch_one` 直接跳过 → **连「文件已存在」的短路都没走到**；
2. 于是转换一步没跑，`~/weights/tv/` 至今为空；
3. 训练脚本按「22k 不可用就回落 1k」自动降级 → G1 用 `pretrained:true` 开跑；
4. 本批唯一的变量（22k）在第一个 epoch 之前就没了，而 summary 会写出一份
   看起来成功的「与 G 批等效的 512+1k 复现」。

### 规则

1. **判据必须是「值」，不是「键/子串出现」**：
   `grep -qiE ':[[:space:]]*"?(true|auto|manual)"?'`。
   同类错误已经第 4 次（`grep -c "no_prob"`、`grep -c "convnext_large"`、
   `sha256`、这次的 `"gated"`）：**凡是 `grep -q` 不加锚点，就当它写错了。**

2. **本地已有的、可自证的产物，不该受任何外部服务的判定支配。**
   文件 sha256 与官方 LFS 一致，就已经证明了「字节是官方的」——
   这时再问一次 API 没有信息增益，只会把「计算节点没外网 / API 超时 / 门卫写错」
   变成训练起不来的原因。⇒ 顺序必须是：**先本地自证放行，再联网判定**。

3. **「自动降级」只有在降级后仍能回答本批问题时才允许**。
   本批问的是「22k 有没有用」，回落成 1k 就答不了 ⇒ 改成 fail-loud（`[BLOCKED]` 停）。
   降级设计的审查问题只有一句：**降级之后，这一轮还能不能回答这一轮的问题？**

4. **每个门卫都要配一个「喂事故形状」的回归测试**，并且**反证它能抓住旧写法**。
   本次的锁是 `scripts/test_gate_license.sh`：9 个 case（`gated:false` 放行、
   `true/auto/manual` 拒绝、`cc-by-nc-4.0` 与 `non-commercial` 拒绝、取不到要人工核），
   并接受 `$1` 指向别的脚本 —— 用它跑一份「换回旧判定」的副本会立刻 FAIL。
   只写「新写法能过」不算验证，**旧写法必须挂**。

