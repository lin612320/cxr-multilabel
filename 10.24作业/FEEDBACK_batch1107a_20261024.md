# batch_20261107_a 提交被门禁拦截（零提交，未跑任何训练）

- 时间：2026-10-24（服务器时间）
- 仓库：`~/projects/cxr-multilabel`，HEAD **`7fa11ee74809c2467d475fa5f384b04edd04c4fd`**（= `cbc7300` + 提示词文档提交）
- 结论：`submit.sh` 在【1】代码前置检查出现 **1 条误判 FAIL**，最终打印 `[FAIL] 前置检查未通过，未提交`，**没有 sbatch、没有 job id、没有日志、没有占用 GPU**。
- 处置：按作业单要求**原样停下**，未改任何文件、未手工 sbatch、未重试。

## 一、前置（全部通过）

| 检查 | 结果 |
|---|---|
| `df -h ~` | 828T 可用（≥30GB，未删任何 `epoch_*.pth`） |
| `run_selftest.py` | `SELFTEST PASSED`（19/19，已 source venv） |
| `v1_320` 缓存 | `/home/scc/pb24010438/projects/cxr-cache/v1_320` 在 |
| `git pull` | `7fa11ee`（≥ 要求的 `cbc7300`） |
| `experiments/batch_20261107_a/` | `submit.sh` `job.sh` `run_collect.sh` `run_decide.sh` `ensemble_members.txt` `ensemble_members.notes.md` 齐全 |
| `configs/` | `v01_convnextbase_full_e6_grouped_hflip_s42.yaml`、`v02_efficientnetv2m_full_e6_grouped_hflip_s42.yaml` |
| `ensemble_members.txt` | **13 行纯 run_id，注释行 = 0** |
| 两个脚本 | `scripts/pick_final_ensemble.py`、`scripts/collect_member_probs.py` 均在 |

## 二、`submit.sh` 完整输出（原样）

```text
nohup: ignoring input
======================================================================
 提交 batch_20261107_a · 容量线 + 离线决策出 CSV（一个作业）

  为什么是容量：13 个成员单模全挤在 0.795–0.804，集成 Top-20 全落在
  0.8160±0.0004。换组合到顶了，唯一没动过的轴是**容量**。
   v01 convnext_base   fp16≈177MB   （配合 4 个锚点合计 412MB，仍在上限内）
   v02 efficientnet_v2_m fp16≈108MB

  任务 0..1  2 个容量训练（配方与 i01 逐位相同，只换 backbone）
  任务 2     13 个成员 valid+test 概率，各带 hflip-TTA
  任务 3     决策 + **出 submission.csv**（含 0.81514 复现验收点）
======================================================================

【0】自身静态检查：禁止「命令替换里裸用 grep」
  ✅ 没有「命令替换裸用 grep」

【1】代码前置检查
  [FAIL] scripts/collect_member_probs.py 不含 '--tta-out'
  ✅ scripts/collect_member_probs.py 含 'def predict_study'
  ✅ scripts/pick_final_ensemble.py 含 'def perclass_on_set'
  ✅ scripts/pick_final_ensemble.py 含 'GATE_EXPECT'
  ✅ scripts/pick_final_ensemble.py 含 'def best_single_subset'
  ✅ scripts/pick_final_ensemble.py 含 'MIN_TTA_GAIN'
  ✅ src/train.py 含 'grouped_batch'
  ✅ src/train.py 含 'def supcon_loss'
  ✅ src/train.py 含 'provenance'
  ✅ src/dataset.py 含 'rrc_min'

【2】合规硬闸必须真的会拦（5 个用例，约 2 分钟，中间没输出是在 import torch）
  ✅ 医学权重 BioViL      被拦=True 跑完=False
  ✅ 医学权重 XRV         被拦=True 跑完=False
  ✅ test_matched     被拦=True 跑完=False
  ✅ supcon+mixup 互锁  被拦=True 跑完=False
  ✅ 干净配置对照           被拦=False 跑完=True
  ✅ 该拦的全拦住，干净配置没被误拦

【2b】两个新脚本的冒烟（这批的交付点全靠它们）
  ✅ scripts/collect_member_probs.py --help
  ✅ scripts/pick_final_ensemble.py --help
  ✅ collect 认识 --tta-out
  ✅ collect 认识 --limit-studies
  ✅ 没有概率时 RC=2 且明确报错（不是静默出空文件）
  ✅ 两个脚本都能跑，护栏也在

【3】config 合法性
  ✅ config 全部合法（v 组容量点 / e6 / grouped / hflip / 全量）

【4】成员清单
  候选成员 13 个（应为 13 = 4 锚点 + 4 i 组 + s04 + t01 + t02 + 2 容量）
  ✅ 每一行都是合法 run_id（没有注释或标题）
  ✅ 没有医学权重 / test_matched / 蒸馏学生 / 已剔除的 g06
  ✅ 0.81514 复现验收点的 5 个成员全在池子里
  ✅ 2 个新 config 都在清单里

【5】数据与缓存
  ✅ 320 缓存与切分都在（本批只用 320）

[FAIL] 前置检查未通过，未提交
```

退出码：`2`（`nohup` 记录 `Exit 2`）。`squeue -u $USER` 只有表头，`experiments/batch_20261107_a/logs/` 为空/不存在。

## 三、根因：`submit.sh` 的 grep 少了 `--`

`submit.sh` 的【1】检查（约第 58–73 行）：

```bash
for pat_file in \
  "--tta-out|scripts/collect_member_probs.py" \
  ...
do
  pat="${pat_file%%|*}"; f="${pat_file##*|}"
  if grep -qF "$pat" "$REPO/$f" 2>/dev/null; then
    echo "  ✅ $f 含 '$pat'"
  else
    echo "  [FAIL] $f 不含 '$pat'" >&2; FAIL=1
  fi
done
```

`pat` 为 `--tta-out` 时，命令实际是 `grep -qF "--tta-out" file`。GNU grep 把以 `--` 开头的模式当成**选项**，报错并返回 2；stderr 又被 `2>/dev/null` 吞掉，所以只剩一条假的「不含」。

只读实测（未改文件）：

```text
$ grep -qF "--tta-out" scripts/collect_member_probs.py
grep: unrecognized option '--tta-out'
Usage: grep [OPTION]... PATTERNS [FILE]...
Try 'grep --help' for more information.
BARE_RC=2

$ grep -qF -- "--tta-out" scripts/collect_member_probs.py
DASHDASH_RC=0

$ grep -n -- "--tta-out" scripts/collect_member_probs.py
147:    ap.add_argument("--tta-out", default=None,
```

同一份脚本的【2b】却打印 `✅ collect 认识 --tta-out`，因为那一项是用 Python 取 `--help` 输出做子串判断，与【1】口径不同——两个检查互相矛盾，进一步证明是【1】误判。

**建议修法（一处，一个 `--`）**：

```bash
if grep -qF -- "$pat" "$REPO/$f" 2>/dev/null; then
```

其余 9 个模式都不以 `-` 开头，不受影响。修完后按同一份作业单第三节重跑即可；前置只需重新 `git pull`（其余三项本次均已通过）。

## 四、边界

- 未改 `src/`、`scripts/`、`configs/`、`submit.sh`、`ensemble_members.txt`、`--array=...%1`。
- 未手工 sbatch、未重试、未绕过门禁；未删任何 `epoch_*.pth`。
- 仓库停在 `main` / `7fa11ee`；工作区里有历史遗留的 `M experiments/batch_20261019_a/l2_paths.env`，本批未触碰。
- 本批零产物：无 `results/batch_20261107_a/`、无日志、无 job id，不产生回传包。
