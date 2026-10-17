# 发黄建豪 —— 批次A 复盘 + 批次B 就绪（10-17 夜）

> 直接复制「消息正文」发他。

---

## 消息正文

```
建豪，批次A 的数据我逐行核过了，六个 run 全部 exit=0、audit 干净，
你问的 Q5–Q8 和 A100 钉卡的事我都回了。批次B 已经备好，还有一个额外任务。

═══════════════════════════════
① 先说结论：这批只有一个可靠的比较
═══════════════════════════════
01 scratch   0.768503
02 pretrained 0.789168   ← 预训练值 +2.07 分，这是本批唯一的真信号
03 convnext384 0.796365
04 swin384     0.796671
05 densenet320 0.789180
06 convnext320 0.794350

02 和 05 差 0.0000，03 和 04 差 0.0003 —— 这两组不能当结论。
原因：验证集只有 859 个 study，宏平均 AUC 单次重复性误差约 ±0.01，
比这些差值大一个数量级。所以本批实际上只有 01 vs 02 是有效对比。
这不怪谁，是我上一批的设计缺陷：我没放换种子的复跑，量不出噪声底噪。
批次B 的 08 号就是补这个。

═══════════════════════════════
② 最大的发现：我给的 schedule 是错的
═══════════════════════════════
六个 run 的最佳 epoch 是 3、4、4、6、8、15 —— 但每个都跑满 25 epoch
的余弦退火。意思是后面 17–22 个 epoch 全在高学习率上空转，白烧时间。
还把「25 次带噪验证里取最大」当成最终权重，这个数本身偏乐观。

批次B 的修法：epochs 25→10，warmup 2→1。
单 run 从 30–53 分钟压到 12–18 分钟，一天能跑的数量从 12 个变成 30 个。
这是我的错，本可以早一批就发现，谢谢你把这批数据完整跑出来。

═══════════════════════════════
③ 你问的三个问题，逐条答复
═══════════════════════════════
Q5 PyYAML 缺包：已写进 requirements.txt（PyYAML>=6.0）。
   是我漏的，你那个 2 秒失败日志留得很好。
Q6 lr_scheduler 顺序：不是顺序问题，不用改 src/。
   src/train.py 里是 scaler.step(opt) → scaler.update() → sched.step()，
   顺序是对的。只有 05 出现一次，是因为 AMP 的 GradScaler 在第一个
   batch 遇到 fp16 溢出、跳过了那一步 opt.step()，PyTorch 就报了这句。
   影响为零（只跳过 1 个 step），其余 5 个 run 没报正说明当时没溢出。
   以后看到这句不用管。
Q7 CXR_CPUS：调到 4，但并发必须是 1。
   MaxTRESPU 是每用户总量（cpu=4 / gpu=1 / mem=16G），
   现在只有一个作业在跑，就把 4 核全给它，顺带消掉 DataLoader 那条 warning。
   CXR_CONCURRENCY 已经钉成 1，两个值都写在 l2_paths.env 里了。

═══════════════════════════════
④ 脚本已改好，不用再手工 sbatch
═══════════════════════════════
两处改动，就是你说的那个：
  --gres=gpu:A100:1     （读 $CXR_GRES，默认 gpu:A100:1）
  --array=0-7%1         （CXR_CONCURRENCY=1）
  --cpus-per-task=4
直接：
  git pull
  bash experiments/batch_20261018_a/submit.sh
不要再手工拼 sbatch 了 —— 手工命令不进 git，下一批又得重敲一遍，
而且是唯一没法被 audit 核对的部分。

═══════════════════════════════
⑤ ⭐ 本批最重要的一件事：产出一份真实提交文件
═══════════════════════════════
这一步比跑 8 个 run 重要。到目前为止我们在榜上只有一个 53.26，
那是 240 张图 2 epoch 的瞎训模型，等于没有信息。
用批次A 最好的权重（04_swin_t_384，本地 0.796671）跑一次 test：

  cd ~/projects/cxr-multilabel
  source experiments/batch_20261018_a/l2_paths.env

  "$CXR_PYTHON" src/make_submission.py \
    --ckpt results/batch_20261017_a/04_swin_t_384_pretrained/best.pth \
    --cache-dir "$CXR_CACHE_384" \
    --out submission/sub_20261018_swin384.csv \
    --test-csv "$CXR_DATA/cxr_first/test.csv" \
    --batch-size 32 --workers 4

四个要点：
  · 不要加 --thresholds。阈值只影响 Macro-F1，不影响判分的 Macro-AUC，
    加了会多一列 Gate，而 Gate 的语义主办方至今没确认。
  · 必须看到最后一行 SUBMISSION OK。看到 SUBMISSION INVALID 绝对不要上传。
  · 期望：study 数 1,414、14,140 行、300–500 KB。
  · 只要单模型，不要集成。第一份真实成绩是用来校准
    「本地 0.7967 ↔ 线上多少」的，掺了集成就说不清了。

跑完把 sub_20261018_swin384.csv、submission_meta.json、脚本完整 stdout
传回来，我发给子航上传（账号在他那儿）。

═══════════════════════════════
⑥ 批次B：8 个 run，约 100 分钟
═══════════════════════════════
01 convnext320 e10 lr1e-4        对照组，直接对比批次A-06 的 0.794350
02 convnext320 e10 lr2e-4        学习率上探
03 convnext320 e10 lr5e-5        学习率下探
04 swin320      e10 lr1e-4       swin 从没在 320 跑过，补齐空格
05 swin384      e10 lr1e-4       冠军复跑
06 convnext384  e10 lr1e-4       384 档对照
07 convnext320  e10 lr1e-4 ASL   损失函数换一个（代码早写好了，一次没跑过）
08 convnext320  e10 lr1e-4 seed7 换种子复跑，只用来量噪声底噪

流程照旧，顺序不能换：
  pip install "PyYAML>=6.0"
  python ops/scripts/gate.py --batch experiments/batch_20261018_a --expect ops/env.lock
  bash experiments/batch_20261018_a/submit.sh
  → 跑完 →
  python ops/scripts/sync_state.py --batch experiments/batch_20261018_a
  python ops/scripts/audit.py      --batch experiments/batch_20261018_a   # 另一个 agent 实例
  python ops/scripts/report.py     --batch experiments/batch_20261018_a

本批新增一个产物：每个 run 会多一个 val_pred.npz（约 60 KB，图级验证概率）。
这是我刚加的代码，用来在本地复算「聚合方式 / 每类阈值 / 多模型集成」，
不用再花 GPU 重跑。请把它和 metrics.json 一起传回来。

═══════════════════════════════
⑦ 两件小事
═══════════════════════════════
· 我这边 experiments/batch_20261017_a/state.json 被我自己误删了一次。
  gate 发现它不存在会自动重建，不影响任何东西。
  但你服务器上那份不要删，audit 的第 3 项检查要用它。
· RUNBOOK 在 experiments/batch_20261018_a/RUNBOOK.md，
  里面有判据表：怎么读这批结果、哪些差值算噪声、哪些不算。

跑完把 SUMMARY.csv + 8 个 metrics.json + 8 个 val_pred.npz + 那份 submission 传回来。
```

---

## 附：我这边今晚做完的事（自己留着）

| 文件 | 改动 |
|---|---|
| `src/train.py` | `evaluate()` 交还图级概率；收尾落 `val_pred.npz` |
| `requirements.txt` | 补 `PyYAML>=6.0`（Q5） |
| `experiments/batch_20261017_a/l2_paths.env` | 新增 `CXR_GRES=gpu:A100:1`；`CXR_CPUS=4`、`CXR_CONCURRENCY=1` |
| `experiments/batch_20261017_a/submit.sh` | `--gres=$CXR_GRES`；并发默认 1 |
| `experiments/batch_20261018_a/` | 新建：8 config + manifest + RUNBOOK + submit/job/l2_paths |
| `PROJECT.md` 2.9 | 批次A 六 run 实测表 + 四条结论 + 修正后的预算 |

## 附：待办（明天要做）

- [ ] 黄建豪传回 `sub_20261018_swin384.csv` → 林子航上传 → 填进校准曲线（PROJECT.md 2.10）
- [ ] 批次B 跑完 → 看 01 vs 批次A-06（schedule 结论）、|01−08|（噪声底噪）
- [ ] Q1（预训练是否允许）仍是最重要的未确认项，林子航在问主办方
- [ ] 第二份提交打算上多模型集成（批次A 的 6 个权重现成可用，零训练成本）
