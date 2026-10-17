# RUNBOOK · batch_20261017_a

> **给执行侧 agent 的操作手册。**
> 只做手册里写的事。手册没覆盖的情况，写进 `QUESTIONS.md` 停下等答复，
> **不要自己发挥。**

---

## 0. 这个批次是什么

第一批正式实验。**目的不是冲分，是把「本地验证」和「线上分数」对上。**

6 个 run，全部只用 CV 第 0 折（fold 0）：

| # | run_id | 模型 | 分辨率 | 预训练 | 对照目的 |
|---|---|---|---|---|---|
| 01 | `01_densenet121_384_scratch` | densenet121 | 384 | ❌ | **从零训练的锚点** |
| 02 | `02_densenet121_384_pretrained` | densenet121 | 384 | ✅ | CheXpert 经典 baseline |
| 03 | `03_convnext_t_384_pretrained` | convnext_tiny | 384 | ✅ | 现代 CNN |
| 04 | `04_swin_t_384_pretrained` | swin_t | 384 | ✅ | Transformer |
| 05 | `05_densenet121_320_pretrained` | densenet121 | 320 | ✅ | 分辨率对照 |
| 06 | `06_convnext_t_320_pretrained` | convnext_tiny | 320 | ✅ | 低分辨率快速档 |

⚠️ **01 号是刻意从零训练的。** 它回答「预训练到底贡献了多少分」这个问题，
不是配错了。**不要「帮它」加上预训练权重。**

---

## 1. 前置条件（缺一个都别提交作业）

### 1.1 填 `l2_paths.env`

```bash
cd ~/projects/cxr-multilabel
vi experiments/batch_20261017_a/l2_paths.env
```

要确认的四个路径：`CXR_DATA`、`CXR_CACHE_384`、`CXR_CACHE_320`、`CXR_SPLIT`。

### 1.2 生成切分文件（如果还没有）

```bash
source experiments/batch_20261017_a/l2_paths.env
mkdir -p "$(dirname "$CXR_SPLIT")"
$CXR_PYTHON scripts/make_splits.py --data "$CXR_DATA" --out "$CXR_SPLIT"
```

**输出里必须看到 `MD5 bb6f3d283154c2aee6cf898dd9db33cd`。**
不是这个值 → **停下，把实际值报回来**，不要继续。

### 1.3 生成缓存（如果还没有）

```bash
python scripts/make_cache.py --data "$CXR_DATA" --out "$CXR_CACHE_384" --size 384 --workers 8
python scripts/make_cache.py --data "$CXR_DATA" --out "$CXR_CACHE_320" --size 320 --workers 8
```

每档约 5–6 分钟。生成完核对图片数：

```
train 30,344 / valid 1,422 / test 2,218
```

### 1.4 门卫自检 —— 不通过就别提交

```bash
source experiments/batch_20261017_a/l2_paths.env
$CXR_PYTHON ops/scripts/gate.py --batch experiments/batch_20261017_a --expect ops/env.lock
```

- 退出码 **0** → `GATE PASS`，继续
- 退出码 **1** → 产出 `BLOCKED.md`，**停下回报，不要修任何东西**
- 退出码 **3** → 工具自身异常，**停下提问**

---

## 2. 提交

```bash
cd ~/projects/cxr-multilabel
bash experiments/batch_20261017_a/submit.sh
```

它会用 `sbatch --array=0-5%4` 一次性提交 6 个 run，**Slurm 自动限流 4 个并发**——
不需要常驻调度进程。

### ⚠️ 如果作业长时间不开始

很可能是 `MaxTRESPU=cpu=4, gres/gpu=1, mem=16G` 这个「每用户总量」在起作用
—— 那意味着你只能同时占 1 张卡。

处理：编辑 `l2_paths.env` 把 `CXR_CONCURRENCY` 改成 `1`、`CXR_CPUS` 改成 `2`，重提。
**并把实测结论写进 `QUESTIONS.md`** —— 这个数直接决定我们整个吞吐规划。

### 单 run 预估

`densenet121 @384` / 25 epoch / 24,283 张训练图，A100 上估计 **40–70 分钟**。
作业时限 4 小时，有充足余量。

---

## 3. 跑完之后

```bash
# 1) Slurm 作业不会回写 state.json，必须同步一次
python ops/scripts/sync_state.py --batch experiments/batch_20261017_a

# 2) 审计 —— 必须由**另一个 agent 实例**执行，不能是执行员自己
python ops/scripts/audit.py --batch experiments/batch_20261017_a

# 3) 汇总
python ops/scripts/report.py --batch experiments/batch_20261017_a
```

然后把这三样回传：

| 回传 | 说明 |
|---|---|
| `SUMMARY.csv` | 全部 run 的指标一览 |
| `FAILED.md` | 失败/可疑清单 |
| `logs/*.log` | Slurm 原始日志（不要摘要） |

**只回传文本，不要回传 `best.pth`**（112 MB 的权重走 git 会卡死，需要时另说）。

---

## 4. 禁令（违反任意一条即视为任务失败）

1. **禁止修改 `configs/` 下任何文件**
2. **禁止修改 `src/` 下任何代码**
3. **禁止自己生成或修改 `metrics.json`** —— 只能由 `src/train.py` 产出
4. **禁止改 `env.lock`**
5. **禁止为了让 OOM 消失而降 `batch_size` 或分辨率** —— 那是改配置，不是修问题
6. **禁止跳过失败的 run** —— 失败要记录，不是抹掉
7. **禁止把比赛数据、影像、日志片段发到公开平台**
8. **禁止修改 `l2_paths.env` 里的 `CXR_SPLIT` 指向别的文件**

---

## 5. 允许停下提问的情况

- `make_splits.py` 产出的 md5 与声明值不符
- 缓存图片数与上面写的对不上
- 门卫退出码非 0
- 日志里出现 `RUNBOOK` 没提到的警告，且可能影响指标
- 结果数值落在不合理区间（Macro-AUC < 0.5 或 > 0.99）
- 同一原因导致 3 个以上 run 失败
- 磁盘剩余低于 20 GB

**提问格式**（追加到 `QUESTIONS.md`）：

```markdown
## Q-XXX | YYYY-MM-DD HH:MM | 涉及 run: <run_id>
- 处置: 已暂停 N 个 run，其余 M 个继续跑
- 现象: <只写事实，附原始日志行>
- 我已排查: <做过什么>
- 需要答复: <具体问题>
```

---

## 6. 统一用文件协调，别互相喊话

状态都在这些文件里：

```
state.json        每个 run 的状态（脚本维护，禁止手改）
logs/             Slurm 原始日志
results/<batch_id>/<run_id>/   train.log / metrics.json / best.pth
SUMMARY.csv       汇总
FAILED.md         失败清单
QUESTIONS.md      疑问通道
```

出问题先看文件，别先猜。
