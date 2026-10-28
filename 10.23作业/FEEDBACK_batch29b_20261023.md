# FEEDBACK — batch_20261029_b（XRV 归一化验证）

- 日期：2026-10-23
- 平台：科大 107，账号 `pb24010438`
- 仓库：`~/projects/cxr-multilabel`
- HEAD：`3f0f66871d9c0d34d39a13cb509949892f7502f5`（`feat(norm): 支持覆盖归一化 + 用正确口径重测胸部预训练；并加入 SWA 权重平均`）
- 作业号：`109743`（array `0-3%1`，`Students`，A100）
- 结论：**四个 run 全部在启动阶段秒退，未进入第 1 个 epoch；根因是 4 个新 config 的路径写成 `${{...}}` 双层花括号，`os.path.expandvars` 不展开。归一化覆盖功能本身已验证生效。**

---

## 1. 提交与预检

执行 `bash experiments/batch_20261029_b/submit.sh`，RC=0，输出 61 行，关键行如下（原文）：

```
✅ train.py 支持 init_from
✅ train.py 支持归一化覆盖
✅ dataset.py 支持归一化覆盖

归一化自检：
  XRV 口径 → 1024.0（应 ≈1024）
  默认口径 → 2.0（应 ≈2）
  ✅ 两套归一化都能正确生效

4 个胸部权重：
  ✅ xrv_densenet121_all.pth（28M）
  ✅ xrv_densenet121_chex.pth（28M）
  ✅ mocoxr_densenet121_d1w.pth（28M）

切分 md5: bb6f3d283154c2aee6cf898dd9db33cd（期望 bb6f3d283154c2aee6cf898dd9db33cd）
将执行（共 4 个）：
  [0] r01_densenet121_xrvall_normxrv_320_e10_s7_full
       init=xrv_densenet121_all.pth  norm=0.00048828125
  [1] r02_densenet121_xrvchex_normxrv_320_e10_s7_full
       init=xrv_densenet121_chex.pth  norm=0.00048828125
  [2] r03_densenet121_mocoxr_normxrv_320_e10_s7_full
       init=mocoxr_densenet121_d1w.pth  norm=0.00048828125
  [3] r04_densenet121_xrvall_normdefault_320_e10_s7_full
       init=xrv_densenet121_all.pth  norm=默认
Submitted batch job 109743
```

预检本身全部通过；注意它用 shell 的 `$CXR_CACHE_320` 做目录存在性检查，**没有检查 config 内部的字符串插值**，因此没拦住本次问题。

---

## 2. 失败现场

- task 0 日志 `[job] start = 2026-10-23 13:54:08`，host `anode19`，GPU `A100-SXM4-80GB`。
- 四个 task 在约 1 分钟内全部退出（日志 mtime 13:54–13:55），`squeue` 已无本账号作业。
- 结果目录 `results/batch_20261029_b/r01…r04/` 各只有 1 个 `train.log`，**无 metrics.json / val_pred.npz / best.pth**。
- 日志中没有 `[job] end = … exit=` 行：`job.sh` 使用 `set -euo pipefail`，python 失败后脚本直接终止。

四个日志的错误逐字相同（行数 51 / 51 / 51 / 48）：

---

## 3. 完整 stderr（r01，其余 r02/r03/r04 相同）

```
==============================================================================
RUN r01_densenet121_xrvall_normxrv_320_e10_s7_full    device=cuda    seed=7
==============================================================================
  cfg.agg = max
  cfg.amp = True
  cfg.batch_size = 32
  cfg.cache_dir = ${{CXR_CACHE_320}}
  cfg.data_dir = ${{CXR_DATA}}
  cfg.epochs = 10
  cfg.fold = 0
  cfg.head_lr_mult = 10.0
  cfg.init_from = weights/xrv_densenet121_all.pth
  cfg.loss = bce
  cfg.lr = 0.0001
  cfg.model = densenet121
  cfg.norm_mean = 0.5
  cfg.norm_std = 0.00048828125
  cfg.pos_weight = auto
  cfg.pretrained = True
  cfg.seed = 7
  cfg.size = 320
  cfg.valid_official = True
  cfg.warmup_epochs = 1
  cfg.weight_decay = 0.0001
  cfg.workers = 3
⚠️  归一化被覆盖：mean=0.5 std=0.00048828125（不覆盖则用缓存统计值）
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 1124, in <module>
    sys.exit(main())
             ^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/train.py", line 682, in main
    ds = build_datasets(cache_dir, data_dir, args.data_split,
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/dataset.py", line 276, in build_datasets
    cache = CXRCache(cache_dir)
            ^^^^^^^^^^^^^^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/src/dataset.py", line 84, in __init__
    raise FileNotFoundError(f"缓存不完整，缺少 {p}")
FileNotFoundError: 缓存不完整，缺少 ${{CXR_CACHE_320}}/meta.json
[INTERNAL] train.py 异常: FileNotFoundError: 缓存不完整，缺少 ${{CXR_CACHE_320}}/meta.json
```

---

## 4. 根因

新 config 的路径用了**双层花括号**：

```
experiments/batch_20261029_b/configs/r01_densenet121_xrvall_normxrv_320_e10_s7_full.yaml:20
cache_dir: ${{CXR_CACHE_320}}

experiments/batch_20261029_b/configs/r01_densenet121_xrvall_normxrv_320_e10_s7_full.yaml:21
data_dir: ${{CXR_DATA}}
```

（r02 / r03 / r04 完全相同。）

而 `src/train.py` 的取值方式是：

```
658:    data_dir = Path(os.path.expandvars(str(args.data_dir or cfg["data_dir"])))
659:    cache_dir = Path(os.path.expandvars(str(args.cache_dir or cfg["cache_dir"])))
```

`os.path.expandvars` 只识别 `${NAME}` 形式；`${{CXR_CACHE_320}}` 在 `${` 之后是 `{`，不是合法变量名，因此**原样保留**，最终变成字面路径 `${{CXR_CACHE_320}}/meta.json`，`CXRCache.__init__` 找不到 `meta.json` 即报“缓存不完整”。

对照：此前能正常跑的 config 全部是单层花括号——

```
experiments/batch_20261028_b/configs/q01_resnet50_biovil_384_e10_s7_full.yaml:18
cache_dir: ${CXR_CACHE_384}

experiments/batch_20261023_a/configs/j01_*.yaml:22
cache_dir: ${CXR_CACHE_320}
```

缓存本身存在且此前多批可用（`~/projects/cxr-cache/v1_320`，最近批次 28b 用的是 v1_384；320 档在批次 23a/27b 均正常读写）。

---

## 5. 归一化覆盖功能：已验证生效（与本次失败无关）

启动后 5 分钟检查的计数结果：

```
cxr29b_109743_0.log 1    ← R1 有「归一化被覆盖」行
cxr29b_109743_1.log 1    ← R2 有
cxr29b_109743_2.log 1    ← R3 有
cxr29b_109743_3.log 0    ← R4（default）没有，符合设计
```

三份被覆盖的日志内容均为：

```
⚠️  归一化被覆盖：mean=0.5 std=0.00048828125（不覆盖则用缓存统计值）
```

即 `norm_mean` / `norm_std` 的读取与生效路径是通的，R4 也正确保持默认。`submit.sh` 的两套归一化自检（1024.0 / 2.0）同样通过。

---

## 6. 未做的事（边界）

- 未修改 `src/` 任何文件、未修改 `configs/` 任何参数、未修改 `--array` / `--time`。
- 未手工 sbatch、未重跑、未绕过 submit.sh。
- 未删除或重建任何缓存。
- 未 commit / push。
- 未上传任何文件。

---

## 7. 修复建议（供林子航参考）

**推荐（改动最小）**：把 4 个 config 的路径改成单层花括号：

```
cache_dir: ${CXR_CACHE_320}
data_dir: ${CXR_DATA}
```

**备选**：让加载端兼容 `${{...}}`（例如先做一次 `str.replace("{{", "{").replace("}}", "}")`，或改用能处理双花括号的模板），但会扩大改动面，且与其他批次 config 的写法不一致。

建议同时在 `submit.sh` 预检里加一条对 config 插值结果的检查（例如 `grep -q '\${{' configs/*.yaml && FAIL`），避免“预检通过但训练秒退”。

修复推送后，按原流程复跑即可：

1. `git fetch origin && git checkout main && git pull --ff-only`，确认新 HEAD；
2. `bash experiments/batch_20261029_b/submit.sh`，核对 3 个 ✅、归一化自检 1024.0 / 2.0、4 个 run 列表；
3. 5 分钟后检查：R1/R2/R3 各有 1 条「归一化被覆盖」、R4 为 0；`missing(骨干)` 全为「无」；无 Traceback；
4. 4 个 run 串行约 60 分钟，按 job 单打包 `metrics.json / val_pred.npz / train.log`。

---

## 8. 附录：文件与哈希（服务端）

configs：

```
38968cd9bb5c84b308a62ead5e8e92c182d9ef74c70e357dfdb463b9613ad262  r01_densenet121_xrvall_normxrv_320_e10_s7_full.yaml
010397979e32bfb3cb1bdf3f6bc45087c991b1ae973cae8b1f1f980f28232d03  r02_densenet121_xrvchex_normxrv_320_e10_s7_full.yaml
2213657d8a33eaa7ebf98e7de61a6228f43b8427cb4a3c6b7449dfd386876374  r03_densenet121_mocoxr_normxrv_320_e10_s7_full.yaml
cd67d191b3ae6421592ef3f548ed017a1af933debdd6e9f097a9cd742aaceff2  r04_densenet121_xrvall_normdefault_320_e10_s7_full.yaml
```

logs（每行末尾为行数：51 / 51 / 51 / 48）：

```
4dbbc700fad2365f617b7e8eacf510a9c45ccb09fb22a22c5d55e633bbb9c775  cxr29b_109743_0.log
18db1e84e19f652ddcaf60659fa731166fd78446a8b7afeac64cfc190373e115  cxr29b_109743_1.log
1289bfcfd8c88227e3b8cc125f924164fb2b31d24e1ba5fedc422311d469ab6a  cxr29b_109743_2.log
17174b76192e9684e19e63f23d315a3beabdaae6a3060c1a56fc1718bba38a54  cxr29b_109743_3.log
```

结果目录（仅日志）：

```
results/batch_20261029_b/r01_densenet121_xrvall_normxrv_320_e10_s7_full/train.log  850 B
results/batch_20261029_b/r02_densenet121_xrvchex_normxrv_320_e10_s7_full/train.log
results/batch_20261029_b/r03_densenet121_mocoxr_normxrv_320_e10_s7_full/train.log
results/batch_20261029_b/r04_densenet121_xrvall_normdefault_320_e10_s7_full/train.log
```

submit 日志：`/tmp/submit29b.log`（61 行，含上述预检与作业号）。
