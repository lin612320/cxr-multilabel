# FEEDBACK — batch_20261108_a：建 pad 缓存第一步即退出（build_pad_cache.sh:45）

- 日期：2026-10-24
- 代码：HEAD `2dadc8f`（`main`，`436c262` 已确认是祖先）
- 阶段：**一、提交前三项前置全过 → 三、第一步建缓存失败；作业未提交**
- 处置：按纪律停手。未改任何文件、未手工 mkdir 绕过、未手工 sbatch、未删任何 `epoch_*.pth` / npz。

## 1. 前置结果（全过）

| 项 | 结果 |
|---|---|
| 磁盘 | `df -h ~/projects` → 828T Avail（≥ 40 GB） |
| 自检 | `python ops/selftest/run_selftest.py` → 通过 19 / 19，`SELFTEST PASSED` |
| 320 缓存 | `/home/scc/pb24010438/projects/cxr-cache/v1_320` 存在 |
| 拉代码 | `git checkout main && git pull` → HEAD `2dadc8f`；`git merge-base --is-ancestor 436c262 HEAD` → `ANCESTOR_OK` |
| 批次目录 | `build_pad_cache.sh ensemble_members.txt configs job.sh run_collect.sh run_decide.sh run_latency.sh submit.sh` 齐全 |
| configs | 6 个：c01 / c02 / p01 / p02 / w01 / w02 |
| 成员清单 | `wc -l ensemble_members.txt` = **13** |
| 新脚本 | `ops/measure_latency.py`（11,068 B）、`scripts/make_cache.py`（11,324 B）均在 |

工作区残留（未触碰）：`M experiments/batch_20261019_a/l2_paths.env`，以及各历史批次 `results/*`、`?? 10.19作业/` 等未跟踪目录。

## 2. 失败命令与完整输出

```bash
cd ~/projects/cxr-multilabel
mkdir -p experiments/batch_20261108_a/logs
nohup bash experiments/batch_20261108_a/build_pad_cache.sh \
  > experiments/batch_20261108_a/logs/pad_build.log 2>&1 &
# PID=3766779
```

`logs/pad_build.log` 全文：

```text
nohup: ignoring input
======================================================================
 建保长宽比缓存（pad-aspect）
   源数据  = /home/scc/pb24010438/projects/cxr-data/extracted
   输出    = /home/scc/pb24010438/projects/cxr-cache/pad_aspect/v1_320
   进程    = 4
======================================================================

[FAIL] build_pad_cache.sh 在第 45 行异常退出（RC=1）
[1]+  Exit 1                  cd ~/projects/cxr-multilabel && mkdir -p experiments/... && nohup bash ...
```

没有任何图片被解码，`pad_aspect/` 目录未被创建，无 GPU 占用，`squeue` 为空，作业未提交。

## 3. 根因（已只读复现）

脚本第 44–46 行：

```bash
# ---- 磁盘检查：至少留 8 GiB ----
AVAIL_KB=$(df -Pk "$(dirname "$PAD320")" 2>/dev/null | awk 'NR==2{print $4}')
mkdir -p "$(dirname "$PAD320")"
```

`PAD320 = /home/scc/pb24010438/projects/cxr-cache/pad_aspect/v1_320`，其父目录 `pad_aspect/` 尚不存在：

```text
$ ls -ld /home/scc/.../cxr-cache/pad_aspect
ls: cannot access '.../pad_aspect': No such file or directory
ls_RC=2

$ df -Pk /home/scc/.../cxr-cache/pad_aspect
df: /home/scc/.../cxr-cache/pad_aspect: No such file or directory
df_RC=1
```

- `df` 失败返回 1，且错误被 `2>/dev/null` 吞掉；
- 命令替换赋值在 `set -euo pipefail` 下继承失败状态 → 第 45 行直接退出（RC=1）；
- 第 46 行的 `mkdir -p` 根本没执行到，第 51 行的「✅ 磁盘余量」也没打印；
- 由 `trap ... ERR` 打出 `[FAIL] ... 第 45 行`。

即：**首次建缓存（父目录不存在）必然失败；只有父目录已存在时才能过。** 与数据、权限、磁盘余量无关。

## 4. 次要观察

- 脚本实际用 `CXR_CPUS=4`（l2_paths.env 里为 4），不是作业单写的「8 进程」；修好后耗时会比 30–60 分钟偏长。
- `CXR_CACHE_PAD320` 未在 `l2_paths.env` 中定义，脚本走默认 `$(dirname "$CXR_CACHE_320")/pad_aspect/v1_320`，与作业单预期一致，不算问题。

## 5. 建议修法（一行顺序调整即可）

把 `mkdir -p` 提到 `df` 之前：

```bash
# ---- 磁盘检查：至少留 8 GiB ----
mkdir -p "$(dirname "$PAD320")"
AVAIL_KB=$(df -Pk "$(dirname "$PAD320")" 2>/dev/null | awk 'NR==2{print $4}')
```

或给 `df` 加 `|| true`，并在 `AVAIL_KB` 为空时打印明确错误而不是靠 `set -e` 静默退出。

## 6. 现状与下一步

- pad 缓存：**未建**（`pad_aspect/` 不存在），`submit.sh` 未运行。
- 修好后只需 `git pull` 再跑一次 `bash experiments/batch_20261108_a/build_pad_cache.sh`（可重入，无残留需清理）；缓存建完再按原作业单跑 `submit.sh`。
- 未回传、未推分支（本批尚无产物）；`results/batch_20261108_a/` 未创建。
