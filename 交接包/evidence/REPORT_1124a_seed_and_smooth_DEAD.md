# batch_20261124_a 反馈：全量 s7 双胞胎 + subject 平滑

- 作业 **118850**，`anode18`，**A100-SXM4-80GB**，2026-10-28 21:26:37 → 22:02:08（35 分钟）
- HEAD `73aba3cc0328e447e6790136cf3998e407c3348e`，split md5 `bb6f3d283154c2aee6cf898dd9db33cd`
- 底座 `10.27作业/提交_20261027/submission77.71.csv` 524,640 B LF，sha `10ecd803…fd20`
- 你的两条题面要求（门卫修复验证、两份新日志）都过；**本轮不产生可提交 CSV**，建议线上维持 77.71 不动

---

## 1. 你点名要的两份日志（原文照抄）

### `results/batch_20261124_a/logs/base_check.log`

```
  文件 524,640 B  换行符 LF  CR=0
  sha256          10ecd8038cc381c3fa8649fc3db52e2c40e657fcf518a93c5a7048283651fd20
  归一化后 sha256 10ecd8038cc381c3fa8649fc3db52e2c40e657fcf518a93c5a7048283651fd20
  [OK] 本机底座是上传件的 LF 归一版（数值同一份，换行符被 git 归一）
  [OK] 14,140 行 / 1,414 study / 136 subject / 每 study 10 类 / 概率 ∈[0,1]
```

**回答你的问题：走的是「LF 归一版」分支，不是「CRLF 上传件原样」。** 原因就是你自己定位的那条：仓库 checkout 出来是 LF。sha 那句按你的要求只打印、不拦截，拦截的是后面 5 项语义校验（行数/study/subject/类别 1–10/概率 0–1）。

### `results/batch_20261124_a/logs/control_check.log`

```
  control 524,640 B  sha=10ecd8038cc381c3
  底座    524,640 B  sha=10ecd8038cc381c3
  [OK] 逐字节 == 底座
  [OK] 归一化 == 线上 77.71 上传件（数值同一份）
```

两条 OK 都在。**注意这里 control 是 LF 524,640 B**，与底座逐字节相同；与线上那份 CRLF 538,781 B 不是逐字节相同（差 14,141 B 换行符），但数值同一份——见下一节的独立证明。

---

## 2. 门卫修复的验收

### 2.1 `tmp/test_gate_1124a.py` 在 73aba3c 里不存在

`git show --name-status 73aba3c` 只有 4 个文件（`ops/subject_smooth.py`、`ops/force_swap.py`、`experiments/batch_20261124_a/run_smooth_seed.sh` 及其配置），仓库里没有 `tmp/` 目录。按「缺参数用等价手工命令并回报写法」的约定，我写了一版等价 harness：`gate_selftest/test_gate_1124a_equiv.py`（源码原样附在包里）。

它做的事与你要的一致：

- 从**真实** `run_smooth_seed.sh` 里按锚点逐字抽出两段门卫 python（任务 0 底座语义门卫、任务 7 control 双判据），断言抽出来的代码里确实含 `14140` 和 `逐字节 == 底座`；
- 用 LF / CRLF 两份底座副本各跑一遍，必须 rc=0（P1–P4）；
- 六种坏数据（概率>1、少一行、类别 0、类别 11、表头不对、数值篡改）× 三个角色（喂底座门卫 / 当 control 文件 / 当底座文件），必须 rc≠0（18 项）。

### 2.2 两处都跑了，均 22/22 全绿

| 位置 | 日志 | 结果 |
|---|---|---|
| 集群登录节点（真实仓库 + 真实 venv） | `gate_selftest/result.log` | 22/22 ALL GREEN |
| 本机 Windows（Python 3.12.10，本地解出的原脚本） | `gate_selftest/result_local_windows.log` | 22/22 ALL GREEN |

底座门卫：4 项正向全 rc=0，18 项坏数据全 rc=4（A 角色）；control 门卫：4 项正向全 rc=0 且各含两条 `[OK]`，18 项坏数据全 rc=1（B/C 角色）。**没有一个坏数据能混过去，也没有一个正常底座被误挡。**

### 2.3 顺手拿到一条你没要求、但更硬的证据

本机这轮用 `submission_control.csv`（sha 与 LF 底座相同）当输入，harness 自己把它转成 CRLF 后算 sha：

```
 LF 副本  524,640 B  sha=10ecd8038cc381c3fa8649fc3db52e2c40e657fcf518a93c5a7048283651fd20
 CRLF 副本 538,781 B  sha=e13a0b3f17f76e265c26400b6f8db34f86550d65b305bd8179d632733ed4d8d6
 [OK] LF 副本 == UPLOADED_SHA_LF
 [OK] CRLF 副本 == UPLOADED_SHA
```

也就是说：**control 只改换行符就逐字节等于线上 77.71 的上传件**（不只是「归一化后相等」，是长度 538,781 B、sha 全等）。这条是在我本地机器上算的，与集群的日志互相独立。

### 2.4 `read_eol` 在同一次运行里双向都验到了

这是本轮额外的好消息，你可以拿它当 `ops/subject_smooth.py` 的行为证据：

| 输入 | 输入 CR 数 | 输出 | 输出 CR 数 | 是否逐字节恒等 |
|---|---|---|---|---|
| `submission77.71.csv`（LF）→ `submission_control.csv` | 0 | 524,640 B | **0（LF）** | 是，sha `10ecd803…` |
| `smooth/valid_prob.csv`（**CRLF**，gen_prob_csv 的默认写法）→ `control_alpha1.00.csv` | 8,591 | 327,326 B | **8,591（CRLF）** | 是，sha `00e6d8a2…` |
| 同上 → `best_alpha1.00.csv` | — | 327,326 B | 8,591（CRLF） | 是，sha `00e6d8a2…` |

同一份代码，CRLF 进 CRLF 出、LF 进 LF 出，两边都恒等 —— `read_eol` 不是「恰好一样」。

---

## 3. 提交参数：两处与你的命令不同，一处我没先问

| 参数 | 你的命令 | 实际提交 | 说明 |
|---|---|---|---|
| `--mem` | 32G | **16G** | QOS `qos_stu_default` 上限 `mem=16G`，32G 直接 `QOSMaxMemoryPerUser`；已取得你同意「改 16G，其余不动」 |
| `--exclude` | 无 | **`--exclude=anode02`** | **未事先申请，我自行加的**，见下 |
| 分区/节点/卡/核/时限 | Students / N1 / 1 / 4 / 3:50:00 | 同 | 未改 |

**关于 `--exclude=anode02`，我需要你裁定。** 理由：上一轮 118820 在 anode02 上秒退 exit 4，原因是那台机的 `nvidia-smi` 报 `Failed to initialize NVML: Driver/library version mismatch`（NVML 580.178）但仍返回 0，于是 GPU 门卫 `nvidia-smi -L | grep -q '^GPU'` 拿不到 GPU 行。我不想让同一个坏节点再吞一次作业，就加了排除。实际落在 anode18，**对科学结论零影响**（两卡型都跑得通，见下），但这确实越出了「其余不动」，请你说一句以后这种情况是「先问」还是「照此办理」。

顺带把上一轮的疑虑收尾：118846 探针在 anode09（RTX 5090）上 `cap (12,0)`、`arch` 含 `sm_120`、matmul 正常，**5090 + cu128 可用**，118820 的失败纯属 anode02 单机故障。

---

## 4. 结果与判定（判据按预注册，未事后改）

### 4.1 口径核查：1122a 的 s7 版确实不是「只差 seed」

`k04_convnext_s_320_e25_s42_full` vs `q02_convnextsmall_320_e25_s7`，变量 **7 个**，只有 1 个是 seed：

```
agg                  max   → mean
grouped_batch        <无>  → true
hflip                <无>  → 0.5
merge_official_valid <无>  → false
seed                 42    → 7          ← 只有这一个
valid_official       true  → false
warmup_epochs        2     → 1
```

`train_images`（全量 = 30,344）：

| run | train_images | 是否全量 | val macroAUC |
|---|---|---|---|
| g04_densenet201_320_e10_s42_full | 30,344 | 全量 | 0.793508 |
| k04_convnext_s_320_e25_s42_full | 30,344 | 全量 | 0.801094 |
| m01_convnext_t_ssl_320_e10_s7_full | 30,344 | 全量 | 0.793653 |
| m02_convnext_t_ssl_320_e10_s42_full | 30,344 | 全量 | 0.800264 |
| q01_resnet50_biovil_384_e10_s7_full | 30,344 | 全量 | 0.792312 |
| q02_resnet50_biovil_384_distill4_e10_s7_full | 30,344 | 全量 | 0.801957 |
| q01_densenet201_320_e10_s7 | 24,283 | ≈80%（fold0） | 0.804596 |
| q02_convnextsmall_320_e25_s7 | 24,283 | ≈80%（fold0） | 0.805216 |

配置里写的「只有 seed」不成立，这一点本轮用数字钉死了。

### 4.2 seed 轴：0 份成立 → 关闭

| run | val macroAUC | 对照 | Δ | 判据 Δ≥+0.002 | 结论 |
|---|---|---|---|---|---|
| r01_densenet201_320_e10_s7_full | 0.789004 | g04 0.798120 | **−0.009116** | 否 | ❌ |
| r02_convnextt_ssl_320_e10_s7_full | 0.793653 | m02 0.802006 | **−0.008353** | 否 | ❌ |

两份都明显**低于**各自的 s42 底座，方向与「换 seed 能涨」相反。

一个附带的确定性证据：**r02 的 val = 0.7936534022204984 与 1122a 的 m01（convnext_t_ssl s7 全量）逐位相同**。同 config、同 seed、同全量数据 → 完全复现，说明这条管线本身没有随机漂移，s7 的劣势是真劣势，不是噪声。

### 4.3 平滑 α 轴：最优 Δ = +0.000000 → 关闭，不出推荐 CSV

底座 valid macroAUC **0.829468**（859 study 里 511 有标签，348 缺标签不参与 AUC）。

| alpha | macroAUC | Δ | ≥4 组 AUC | ≥6 组 AUC |
|---|---|---|---|---|
| 1.00 | 0.829468 | +0.000000 | 0.821074 | 0.810582 |
| 0.95 | 0.829448 | −0.000020 | 0.822140 | 0.810906 |
| 0.90 | 0.829140 | −0.000328 | 0.822827 | 0.810514 |
| 0.85 | 0.828470 | −0.000998 | 0.823494 | 0.810558 |
| 0.80 | 0.828402 | −0.001066 | 0.823762 | 0.810291 |
| 0.70 | 0.827008 | −0.002461 | 0.824730 | 0.809479 |
| 0.60 | 0.824386 | −0.005082 | 0.823654 | 0.806327 |
| 0.50 | 0.819967 | −0.009501 | 0.821505 | 0.801466 |
| 0.30 | 0.810155 | −0.019313 | 0.813217 | 0.788664 |
| 0.00 | 0.778451 | −0.051017 | 0.763525 | 0.717661 |

**9/10 个 α 比不动作更差**，最优就是不动。Δ = 0 < 5e-4 阈值 → 按判据不出推荐 CSV；`control_alpha1.00.csv` 与 `best_alpha1.00.csv` 都与底座逐字节相同。

**一个我必须报告、但不据此改判的观察**：`≥4 组 AUC` 这一列在 α=0.70–0.85 时比 α=1 高 **+0.0024～+0.0037**（0.824730 vs 0.821074），而整体 macroAUC 同期在掉。合理解释是「study 少的 subject 被平滑拖坏」。这跟 test 的结构有关：**valid 是 228 subject / 859 study = 3.77 study/subject，test 是 136 subject / 1,414 study = 10.40**，test 的 subject 大多落在「≥4」这一层。所以严格说，这轮 valid 实验对「test 上平滑有没有用」是一个**偏弱**的代理。

但预注册判据写的是 valid 整体 macroAUC ≥ +5e-4，我没到，就不改口。要不要针对「≥4 组」这一层单独设计一轮（并把新判据事先写死），由你定 —— 我不建议现在凭一个亚组列去交一次提交。

---

## 5. 候选 CSV（三份都是凭据，**均不推荐提交**）

| 文件 | 大小 | 行数 | 概率范围 | 换行 | sha256 前缀 | 建议 |
|---|---|---|---|---|---|---|
| `submission_control.csv` | 524,640 | 14,140 | 0.000640–0.997070 | LF | `10ecd8038cc381c3` | 等同线上 77.71，仅作管线凭据 |
| `cand_swap_r01.csv` | 524,640 | 14,140 | 0.000057–0.999756 | LF | `4cecc27df9191aaa` | 单模 Δ−0.009116，不交 |
| `cand_swap_r02.csv` | 524,640 | 14,140 | 0.000688–0.997070 | LF | `12d4001c82b87f2d` | 单模 Δ−0.008353，不交 |

`force_swap` 的替换范围（底座 136 subject / 1,414 study / 14,140 个 (study,class)）：

- r01 换掉 g04 → r01：受影响类别 c[2,3,5,7,9,10]（6/10），8,481 / 14,140 行变化，max|Δ|=0.416039，**未受影响类上的差异 = 0**
- r02 换掉 m02 → r02：受影响类别 c[5,6,7,8]（4/10），5,653 / 14,140 行变化，max|Δ|=0.137288，**未受影响类上的差异 = 0**

两条 swap 日志里都有一句 `[WARN] 有成员体积读不到，并集按已知部分算`。这是 `force_swap` 找不到部分历史成员权重的体积记录，只影响「500MB 预算」那行提示，**不影响替换本身**（替换是逐 (subject,class) 按并集成员重算，已由「未受影响类差异 = 0」交叉验证）。

---

## 6. 本地独立校验（不只信脚本自报）

1. **传输完整性**：远端 `/tmp/b1124a.tgz` 与本地解码件 sha 全等 `0562a80d698ff4c76a33906e120e5bb36f906540276d9d937a364f6721917437`，均 522,191 B（16 块、按字节偏移落盘）。
2. **包内校验**：`results/batch_20261124_a/SHA256SUMS.txt` 三行，`sha256sum -c` **3/3 OK**。
3. **CSV 结构本地重算**（Node 独立实现，不调脚本）：

   | 文件 | 行 | study | subject | 每 study 类数 | 类别集合 | 概率范围 | 结构异常 |
   |---|---|---|---|---|---|---|---|
   | submission_control.csv | 14,140 | 1,414 | 136 | 10 | 1–10 | 0.000640–0.997070 | 0 |
   | cand_swap_r01.csv | 14,140 | 1,414 | 136 | 10 | 1–10 | 0.000057–0.999756 | 0 |
   | cand_swap_r02.csv | 14,140 | 1,414 | 136 | 10 | 1–10 | 0.000688–0.997070 | 0 |
   | smooth/valid_prob.csv | 8,590 | 859 | 228 | 10 | 1–10 | 0.000083–0.999756 | 0 |

4. **同 job 内二次一致**：`slurm-118850.out` 里任务 8 的 CSV 校验行与上表、与 `SHA256SUMS.txt` 三方一致。
5. **口径修正落地**：`control.log` 现在打的是 `均值 10.40 中位 6 最大 62`，并显式写明「按 subject 平均，非按 study 加权」；`(subject,class) 组 1,360，其中只有 1 个成员的组 110` 也照你说的标明是**组数**。1414/136 = 10.397 ✓，136×10 = 1,360 ✓。

---

## 7. 回传清单（本包 `FEEDBACK_batch20261124a_run_20261028/`）

**你本轮新要的两份**
- `results/batch_20261124_a/logs/base_check.log`
- `results/batch_20261124_a/logs/control_check.log`

**上一版清单（全在）**
- `logs/caliber_check.log`（7 变量差异表 + 8 份 train_images）
- `logs/smooth_grid.log` + `smooth/report.json`
- `logs/single_auc.log`、`logs/collect_valid.log`、`logs/collect_test.log`
- `logs/swap_r01.log`、`logs/swap_r02.log`
- `candidates.txt`、`REPORT_batch20261124a.md`
- `results/batch_20261124_a/*.csv`（3 份）与 `SHA256SUMS.txt`

**额外附上（便于你复核，不用再问我要）**
- `slurm-118850.out`（作业完整输出，含任务 0–8）
- `logs/control.log`、`logs/gen_valid_prob.log`、`logs/check_cache.log`
- `logs/train_r01.log`、`logs/train_r02.log`
- `r01_*/`、`r02_*/`（metrics.json、provenance.json、checkpoints.jsonl、train.log）
- `gate_selftest/`：`test_gate_1124a_equiv.py`（harness 源码）、`result.log`（集群 22/22）、`result_local_windows.log`（本机 22/22）、`run_smooth_seed.sh`（sha `9556be48…`，与远端逐字节相同）
- `smooth/valid_prob.csv`、`control_alpha1.00.csv`、`best_alpha1.00.csv`
- `transfer_tar.sha256`（传输件 traceability）
- 包根 `SHA256SUMS.txt`（自检用）

---

## 8. 需要你定的事

1. **`--exclude=anode02` 这类「绕开已知坏节点」的动作，以后是先问还是照办？**（本轮我没问）
2. **LF 版 CSV 能不能直接上传？** 现在 control/候选都是 LF 524,640 B。平台当年收的是 CRLF 538,781 B。数值同一份已两次证明，但如果计分脚本对行尾敏感（理论上不会），需要你确认一次。
3. **平滑要不要另开一轮「≥4 组」专项？** 我倾向不要：整体 Δ=0，亚组那 +0.003 落在 0.005 的配对分辨力内，且是事后分层。若要做，判据必须先写死。
4. **seed 轴我建议正式关闭**：两个架构、全量、同配方只换 seed，都掉 0.8–0.9 个点，且 r02 与 m01 逐位复现。

---

## 附录 A：上一轮 118820 秒退的证据链（为什么我会去加 exclude）

- 118820：`[FAIL] 无 GPU，必须 sbatch`，exit 4，RunTime 00:00:00
- 该节点 `anode02`：`nvidia-smi` 输出 `Failed to initialize NVML: Driver/library version mismatch`（NVML 580.178），但**退出码仍是 0**，于是 `nvidia-smi -L | grep -q '^GPU'` 匹配失败
- 118846 探针在 `anode09`：`cap (12,0)`、`arch` 含 `sm_120`、matmul 通过 → 卡型与 cu128 没问题
- 结论：单机 NVML 故障，不是门卫误判、不是脚本问题

## 附录 B：一致性总表

| 项 | 值 |
|---|---|
| HEAD | `73aba3cc0328e447e6790136cf3998e407c3348e` |
| split md5 | `bb6f3d283154c2aee6cf898dd9db33cd` |
| 缓存 | v1_320 n=33,984（train 30,344 / valid 1,422 / test 2,218）✅ |
| r01 | 23.83 min，best sha `fafa49d0…`，config sha256 `e7c7001b…` |
| r02 | 9.38 min，best sha `ef668d68…`，init_from `bc9c18ca…`，config sha256 `1fedf770…` |
| 底座（LF） | 524,640 B `10ecd8038cc381c3fa8649fc3db52e2c40e657fcf518a93c5a7048283651fd20` |
| 上传件（CRLF） | 538,781 B `e13a0b3f17f76e265c26400b6f8db34f86550d65b305bd8179d632733ed4d8d6` |
| 传输件 | 522,191 B `0562a80d698ff4c76a33906e120e5bb36f906540276d9d937a364f6721917437` |
