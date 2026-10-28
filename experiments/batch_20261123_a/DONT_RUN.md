# ⛔ 这一批不要跑（2026-11-24 结论，前提已证伪）

## 这批原本想干什么

`u01`~`u05` 的出发点是这句话：

> 「池里 15 个成员都是 `fold: 0`，`valid_official` 没开，所以它们只看了 80% 的训练数据。
> 把数据从 80% 补到 100%，是唯一还没被利用的杠杆。」

## 为什么它是错的

这句话**不成立**。池里的成员绝大多数是 `valid_official: true` 的**全量**训练
（`train_images = 30,344`，不是 fold0 的 24,275）。

18 个池成员里 16 个全量；唯一的 fold0 成员是 `batch_20261122_a` 里新训的
`q01/q02/q03`（而它们恰恰不是全量，见下面第 3 条）。

证据：抽查 5 个底座 member 的 `train.log`，启动行均为
`cfg.valid_official = True`、`train 30,344 图 / 18,513 study`。

## 逐份看，u01~u05 全是「等价重跑」

| run | 配置 | 与池里哪个成员等价 | 结论 |
|---|---|---|---|
| u01 | densenet201   e10 s42 full | `g04_densenet201_320_e10_s42_full` | 等价重跑 |
| u02 | convnext_s    e25 s42 full | `k04_convnext_s_320_e25_s42_full` | 等价重跑 |
| u03 | convnext_t_ssl e10 s42 full | `m02_convnext_t_ssl_320_e10_s42_full` | 等价重跑 |
| u04 | convnextbase  e10 s7  full | `w02_convnextbase_full_e10_grouped_hflip_s7` | 等价重跑 |
| u05 | effv2s        e6  s7  full | `i05_efficientnetv2s_full_e6_grouped_hflip_s7` | 等价重跑 |

跑完得到的是**与现有成员统计等价**的模型，对融合 AUC 的期望贡献为 0，
却要花掉约 6 小时卡时。

## 真正该做的是这一批

`experiments/batch_20261124_a/`：

- `r01` = densenet201   e10 **s7** full ← `g04` 的全量 s7 双胞胎
- `r02` = convnext_t_ssl e10 **s7** full ← `m02` 的全量 s7 双胞胎

依据：线上两次「seed 42→7」都涨（`i04→i05` **+0.12**、`w01→w02` **+0.08**），
唯一一次换配方（`w01→x01` mixup02）没涨。

而 `batch_20261122_a` 的 `q01/q02/q03` **并没有公平测过这条方向** ——
它们的 config 写着「与底座只差 seed 一行」，实际还改了
`valid_official: false`（只吃 80% 数据）、`agg: mean`、`grouped_batch`、`hflip`、`warmup`。
所以它们掉 0.0143 / 0.0101 / 0.0073 里，seed 的贡献根本分不出来。
详见 `batch_20261124_a` 的 `caliber_check.log`。

## 如果将来还想「补数据」

先跑 `ops/check_cache.py` 和一句 `metrics.json` 抽查，确认新增成员的
`train_images == 30344`，否则口径不对，结论一律不采信。
