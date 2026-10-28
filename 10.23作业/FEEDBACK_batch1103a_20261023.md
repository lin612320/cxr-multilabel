# FEEDBACK — batch_20261103_a（7 训练 + 1 纯推理，未提交）

- 日期：2026-10-23（服务器 CST；提交发生在 18:05 左右，证据补采于 22:12）
- 平台：科大 107，账号 `pb24010438`
- 仓库：`~/projects/cxr-multilabel`
- HEAD：`719f8d933f26cdcecde5fd098f70f37cd8a7d371`（`719f8d9`，满足 ≥719f8d9）
- 结论：**两个作业都没有提交。** `submit.sh` 在打印「将执行的 7 个 run：」之后以 **RC=1 静默退出**，没有打印任何 `[0]`–`[6]` 配置行、没有 `[FAIL]` 文案、没有 sbatch 回显。原因不是合规硬闸，也不是 config 有问题，而是脚本自身在 `set -euo pipefail` 下被**可选键的 grep 返回值**打断。已按纪律停下，未改脚本、未手工 sbatch、未重试。

---

## 1. 前置检查（全部通过）

| 项目 | 结果 |
|---|---|
| 磁盘 `df -h /home` | `nexdata_p300s 983T 153T 830T 16% /home` → 可用 **830T**，远大于 30 GB 门槛 |
| `ops/selftest/run_selftest.py` | **通过 19 / 19，SELFTEST PASSED**，RC=0 |
| 缓存目录 | `~/projects/cxr-cache/v1_320`、`~/projects/cxr-cache/v1_384` 均存在 |
| `git fetch / checkout main / pull` | `e47ad58..719f8d9 main -> origin/main`，HEAD = **719f8d933f26cdcecde5fd098f70f37cd8a7d371** |
| 批次目录 | `clean_members.md  job_infer.sh  submit.sh  configs  job.sh  作业单.md`，齐全 |
| configs | 7 个：`e01 e02 e03 g01 g02 g03 g04`，齐全 |
| `grep -c "class EMA" src/train.py` | **1** |
| `grep -c "class GroupedStudyBatchSampler" src/train.py` | **1** |
| `grep -c "class ViewFusedModel" src/train.py` | **1** |

未改动任何文件；`git status` 中只有此前就存在的本地条目（`M experiments/batch_20261019_a/l2_paths.env`、`?? results/` 等），与本批无关。

---

## 2. 提交输出全文（`/tmp/submit1103a.log`，59 行，stderr 已并入）

执行：`bash experiments/batch_20261103_a/submit.sh`，返回 **RC=1**。

```
======================================================================
 提交 batch_20261103_a

 作业1 训练（7 个 run，约 182 分钟）
  ── 增强 × EMA ──────────────────────────────────────
   e01 基线              全关（判据零点）
   e02 hflip 0.5         只加水平翻转
   e03 hflip + EMA       组合
  ── 老师方向 2：同一次会诊多视角 ────────────────────
   g01 grouped + study_equal    每个 study 一票
   g02 grouped only             控制组（只改 batch 组织）
   g03 grouped + 一致性损失      同 study 各图预测互拉
   g04 view_dim=5               AP/PA/LATERAL/LL 进分类头

 作业2 合规集成（纯推理，17 个干净成员，约 20 分钟）
   把干净成员的 test study 级概率缓存成 npz

 合计约 3.4 小时
======================================================================

【1】代码前置检查
  ✅ src/train.py 含 'class EMA'
  ✅ src/train.py 含 'AUG_KEYS'
  ✅ src/train.py 含 'class GroupedStudyBatchSampler'
  ✅ src/train.py 含 'class ViewFusedModel'
  ✅ src/train.py 含 'study_equal'
  ✅ src/train.py 含 'view_consistency'
  ✅ src/train.py 含 'sha256_file'
  ✅ src/train.py 含 'provenance'
  ✅ src/dataset.py 含 'load_view_map'
  ✅ src/dataset.py 含 'VIEW_NAMES'
  ✅ scripts/collect_member_probs.py 含 'collect_member_probs'

【2】合规硬闸必须真的会拦（不是看代码，是让它炸一次）
  ✅ 医学权重 BioViL      被拦=True 跑完=False
  ✅ 医学权重 XRV         被拦=True 跑完=False
  ✅ 医学权重 MoCo        被拦=True 跑完=False
  ✅ test_matched     被拦=True 跑完=False
  ✅ 干净配置对照           被拦=False 跑完=True
  ✅ 该拦的全拦住，干净配置没被误拦

【3】干净成员清单与代码里的一致性
  clean_members.md 里 17 条 / job_infer.sh 数组里 17 条
  ✅ 两处一致
  ✅ 数组里每个成员都能在干净清单里找到
  ✅ 数组里没有医学权重 / test_matched / 其蒸馏学生

【4】config 插值自检
  ✅ 没有双层花括号
  ✅ 全部 config 的 data_dir / cache_dir 合法

【5】config 组合自检（必填键 + 互锁）
  ✅ 7 个 config 必填键齐全、互锁正确、无禁用项

【6】数据与缓存
  ✅ 320 / 384 缓存与切分都在

切分 md5: bb6f3d283154c2aee6cf898dd9db33cd（期望 bb6f3d283154c2aee6cf898dd9db33cd）
将执行的 7 个 run：
```

日志到此结束，之后直接回到 shell 提示符；没有 `[0]`–`[6]`，没有「提交 作业1…」，没有 job id。

---

## 3. 失败现场

- `squeue -u $USER`：**空**（只有表头），无排队/运行作业。
- 没有任何 job id 产生，`cxrT1` / `cxrT2` 均未提交。
- `experiments/batch_20261103_a/logs/` 为空目录（18:05 由预检创建）。
- `results/batch_20261103_a/` 为空目录，无任何 run 产物。
- 没有产生 `epoch_*.pth` / `best.pth` / `provenance.json` / `checkpoints.jsonl` / `_infer/test_probs_clean.npz`。

---

## 4. 根因定位

`submit.sh` 第 20 行：

```bash
set -euo pipefail
```

第 231–244 行（打印配置清单的循环）：

```bash
231:echo ""
232:echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
233:echo "将执行的 7 个 run："
234:i=0
235:for f in $(ls "$HERE"/configs/*.yaml | sort); do
236:  MD=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}')
237:  SM=$(grep -E '^size:' "$f" | head -1 | awk '{print $2}')
238:  EP=$(grep -E '^epochs:' "$f" | head -1 | awk '{print $2}')
239:  HF=$(grep -E '^hflip:' "$f" | head -1 | awk '{print $2}')
240:  EM=$(grep -E '^ema_decay:' "$f" | head -1 | awk '{print $2}')
241:  GB=$(grep -E '^grouped_batch:' "$f" | head -1 | awk '{print $2}')
242:  SE=$(grep -E '^study_equal:' "$f" | head -1 | awk '{print $2}')
243:  VC=$(grep -E '^view_consistency:' "$f" | head -1 | awk '{print $2}')
244:  VD=$(grep -E '^view_dim:' "$f" | head -1 | awk '{print $2}')
```

第一个 config 是 `e01_cnxtt_320_e10_s42_f0_base.yaml`（基线「全关」），里面**本来就没有 `hflip:` 键**。第 239 行 `grep` 无匹配返回 1；在 `pipefail` 下整条管道返回 1；命令替换赋值失败；`set -e` 立即终止脚本。因为失败发生在第 1 个 run 的摘要打印之前，所以日志正好停在「将执行的 7 个 run：」。

第 239 行之后用了 `${HF:-0}` 这类默认值，说明这些键**设计上就是可选的**；配置文件没有写错，预检【5】也确认「7 个 config 必填键齐全」。问题只在摘要循环用 `grep` 严格取值，与 `set -e` 冲突。

### 4.1 现场复现（未修改任何文件）

在交互 shell 里原样执行同一行：

```bash
( set -euo pipefail; HF=$(grep -E '^hflip:' ~/projects/cxr-multilabel/experiments/batch_20261103_a/configs/e01_cnxtt_320_e10_s42_f0_base.yaml | head -1 | awk '{print $2}'); echo NOT_REACHED ); echo SUB_RC=$?
→ SUB_RC=1
```

`NOT_REACHED` 没有打印，与 `submit.sh` 行为一致。

### 4.2 各 config 缺失的可选键

| run | 缺失键 |
|---|---|
| e01 | hflip, ema_decay, grouped_batch, study_equal, view_consistency, view_dim |
| e02 | ema_decay, grouped_batch, study_equal, view_consistency, view_dim |
| e03 | grouped_batch, study_equal, view_consistency, view_dim |
| g01 | hflip, ema_decay, view_consistency, view_dim |
| g02 | hflip, ema_decay, study_equal, view_consistency, view_dim |
| g03 | hflip, ema_decay, study_equal, view_dim |
| g04 | hflip, ema_decay, grouped_batch, study_equal, view_consistency |

因为 e01 就缺 `hflip`，脚本在第一个 config 上即退出；后续 config 的缺失键不会再被触发。

---

## 5. 与合规硬闸无关（重要）

- 【2】四项硬闸全部实测有效：BioViL / XRV / MoCo / `test_matched` 均 `被拦=True 跑完=False`，干净配置 `被拦=False 跑完=True`。
- 本次**没有出现任何 `[合规]` 报错**，也没有 `allow_medical_pretrained` / `allow_test_peek`。
- 属于「提交脚本在提交前的展示阶段自行退出」，与护栏无关。

这是同一类问题的第二次出现：批次31 曾因 `set -o pipefail` + 缺 `mil:` 键导致 `submit.sh` 静默退出（RC=1、未提交），当时改用手工等价 sbatch；本次按纪律**没有**绕过。

---

## 6. 未做的事（边界）

- 未修改 `src/` 任何文件（一个字节都没有）。
- 未修改 `configs/` 任何参数（epochs / seed / lr / hflip / ema_decay / view_dim 均未动）。
- 未修改 `submit.sh`、`job.sh`、`job_infer.sh`、`clean_members.md`、`作业单.md`。
- 未改 `--array=...%1` / `--time`。
- 未给任何 config 加 `allow_medical_pretrained` / `allow_test_peek`。
- 未手工 sbatch、未重试、未换配置绕过。
- 未删除任何 `epoch_*.pth`（本批未产生）。
- 未 commit / push；未上传任何文件；未动批次E 第2批。

---

## 7. 修复建议（供林子航参考，我没有改）

**推荐（改动最小）**：给 9 个取值加 `|| true`，避免可选键缺失触发 `set -e`：

```bash
HF=$(grep -E '^hflip:' "$f" | head -1 | awk '{print $2}' || true)
EM=$(grep -E '^ema_decay:' "$f" | head -1 | awk '{print $2}' || true)
GB=$(grep -E '^grouped_batch:' "$f" | head -1 | awk '{print $2}' || true)
SE=$(grep -E '^study_equal:' "$f" | head -1 | awk '{print $2}' || true)
VC=$(grep -E '^view_consistency:' "$f" | head -1 | awk '{print $2}' || true)
VD=$(grep -E '^view_dim:' "$f" | head -1 | awk '{print $2}' || true)
```

`MD` / `SM` / `EP` 三个必填键可保持不变。

**备选**：用 `awk` 一次取值并在缺键时输出空串（如 `"$f"` 直接 `awk -F': *' '$1=="hflip"{print $2; exit}'`，awk 无匹配也返回 0）。

**建议顺带加自检**：两条 `sbatch` 后检查 job id 是否为空，例如：

```bash
J1=$(sbatch ... ); echo "$J1"
[ -n "$J1" ] || { echo "[FAIL] 作业1 未提交" >&2; exit 2; }
```

避免「预检全绿、脚本静默退出、看起来像提交了」再次发生。

---

## 8. 修复后的复跑流程（原样，不跳步）

1. `git fetch origin && git checkout main && git pull --ff-only`，确认新 HEAD；
2. `bash experiments/batch_20261103_a/submit.sh`，核对：
   - 11 行 ✅ 代码特征；
   - 5 行合规硬闸（4 个 `被拦=True`、干净配置 `被拦=False`）；
   - 干净成员 17/17 一致；
   - 切分 md5 `bb6f3d283154c2aee6cf898dd9db33cd`；
   - **7 行配置清单 `[0]`–`[6]`**（本次缺的就是这一段）；
   - 两条 sbatch 各自返回 job id（`cxrT1` / `cxrT2`）。
3. 作业1 起来 5 分钟内做七条 grep（训练增广 / EMA / grouped_batch / study_equal / view_consistency / 体位条件头 / 备查材料已落盘）+ Traceback 必须为空；
4. 作业2 完成后 `grep -h "成功\|缺失\|失败"`，期望成功 17 / 请求 17；
5. 按 §六 打包 `metrics.json / provenance.json / checkpoints.jsonl / val_pred.npz / train.log` + `_infer/`，推 `results/batch_20261103_a` 分支；`epoch_*.pth` / `best.pth` 走网盘。

---

## 9. 附录：哈希（服务端）

```
HEAD  719f8d933f26cdcecde5fd098f70f37cd8a7d371

f119e961baa6fc8711d29e40cc1c2eea968b4754d3c2614888226f04613f172a  experiments/batch_20261103_a/submit.sh
a5e0eb394df931dd6d6262a282e9b71b3fc86cd27ff004f4360ffe16f7a5eafc  /tmp/submit1103a.log
```

configs md5：

```
b2da4f44dba06f247fb4adf757d2ac8a  e01_cnxtt_320_e10_s42_f0_base.yaml
2372dac349d2cf9b0da8abda6da0a89a  e02_cnxtt_320_e10_s42_f0_hflip.yaml
8899571a87718c95ad713a36b7551522  e03_cnxtt_320_e10_s42_f0_hflip_ema.yaml
19dbc4969798c681524c8878ab35243e  g01_cnxtt_f0_study_equal.yaml
c498dbc48f01703e7420e3f4493aa733  g02_cnxtt_f0_grouped_only.yaml
8c2632923f22ee9d575029e37f8d238e  g03_cnxtt_f0_view_consistency.yaml
ed7130031b1dd861a2d551e0308719d9  g04_cnxtt_f0_view_head.yaml
```

预检其他事实：`selftest` 19/19；磁盘可用 830T；`v1_320` / `v1_384` 均在；切分 md5 `bb6f3d283154c2aee6cf898dd9db33cd`。
