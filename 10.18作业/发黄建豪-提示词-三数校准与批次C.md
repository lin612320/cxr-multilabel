> **这段是给黄建豪的 agent 团队的提示词，直接整段复制过去。**
> 人读的版本在 `10.18作业\发黄建豪-线上7380之后的下一步.md`。

---

```
【任务】CXR 多标签项目 · 三数校准 + 批次C

你是执行方。你只负责按命令跑、按格式交，不做技术判断、不改 src/ 和 configs/、
不为了"让它跑通"而绕过任何检查。跑不动就停下报错，不要自己想办法。

═══════════════════════════════
一、背景（读一遍，但不要据此下结论）
═══════════════════════════════
线上第 2 次提交 73.80，同权重本地 fold-0 是 79.67，差 5.87 分。
测试集自身的抽样标准误只有 0.77 分，所以这是结构性偏差，不是运气。

林子航已在本机查明其中 43% 来自数据组成偏移：
  · 体位：test 里 AP 占 49.1%，train/valid 只有 40% 左右
  · 图数：test 里「单图 study」占 54.8%，fold-0 只有 46.0%
  · 同一份权重，只AP/单图 study 宏平均 0.7430，含PA/多图 0.8439 —— 差 10 分
按 test 的实际组成给 fold-0 重加权，分数从 0.7976 掉到 0.7724。

还剩 3.4 分没解释。本任务就是去量它。

═══════════════════════════════
二、前置（任一不符就停下报告）
═══════════════════════════════
1. cd ~/projects/cxr-multilabel && git pull
   必须包含提交 2b6d3ec（新增 src/calibrate.py）。用下面确认：
     git cat-file -e 2b6d3ec^{commit} && echo OK
   若报错说明没拉到，停下报告。
2. source experiments/batch_20261019_a/l2_paths.env
3. 确认文件存在：src/calibrate.py
4. 确认两个缓存和切分都可读（gate 跑过就说明没问题）

═══════════════════════════════
三、任务 1（最急，2 条命令，各约 2 分钟）
═══════════════════════════════
对两份权重各算三个数：官方 valid / fold-0 原始 / fold-0 按 test 组成重加权。

命令 A —— 上线过的那份权重（批次A-04，384px）
  cd ~/projects/cxr-multilabel
  source experiments/batch_20261019_a/l2_paths.env
  "$CXR_PYTHON" src/calibrate.py \
    --ckpt results/batch_20261017_a/04_swin_t_384_pretrained/best.pth \
    --cache-dir "$CXR_CACHE_384" --data-dir "$CXR_DATA" \
    --folds "$CXR_SPLIT" --fold 0 \
    --out results/calibration_A04_swin384.json

命令 B —— 同架构、320px 的对照（批次B-04）
  "$CXR_PYTHON" src/calibrate.py \
    --ckpt results/batch_20261018_a/04_swin_t_320_e14_lr1e4/best.pth \
    --cache-dir "$CXR_CACHE_320" --data-dir "$CXR_DATA" \
    --folds "$CXR_SPLIT" --fold 0 \
    --out results/calibration_B04_swin320.json

⚠️ A 必须配 CXR_CACHE_384，B 必须配 CXR_CACHE_320。配错脚本会直接失败，
   这是刻意设计的（混分辨率会静默算错，比报错危险得多）。

这两条**只做推理**，不训练、不写结果到 results/<batch>/、不占 run 名额。

═══════════════════════════════
四、任务 2（可与任务 1 排队，8 个 run，约 105 分钟）
═══════════════════════════════
包已在 experiments/batch_20261019_a/，RUNBOOK 全套，照做：
  python ops/scripts/gate.py --batch experiments/batch_20261019_a --expect ops/env.lock
  bash experiments/batch_20261019_a/submit.sh
  # 跑完
  python ops/scripts/sync_state.py --batch experiments/batch_20261019_a
  python ops/scripts/audit.py      --batch experiments/batch_20261019_a   # 另一个 agent 实例
  python ops/scripts/report.py     --batch experiments/batch_20261019_a

本批 8 个 run 是 folds 1–4 × {swin320 e14, convnext320 e10}。
fold 0 复用批次B 的 01/04，不要重复训练。

═══════════════════════════════
五、任务 3（几分钟，任务 2 跑完后）
═══════════════════════════════
生成 6 模型 320 集成提交文件。**只许用 320 的 6 个权重，05/06 是 384 不许混。**

  "$CXR_PYTHON" src/make_submission.py \
    --ckpt \
      results/batch_20261018_a/01_convnext_t_320_e10_lr1e4/best.pth \
      results/batch_20261018_a/02_convnext_t_320_e10_lr2e4/best.pth \
      results/batch_20261018_a/03_convnext_t_320_e10_lr5e5/best.pth \
      results/batch_20261018_a/04_swin_t_320_e14_lr1e4/best.pth \
      results/batch_20261018_a/07_convnext_t_320_e10_lr1e4_asl/best.pth \
      results/batch_20261018_a/08_convnext_t_320_e10_lr1e4_seed7/best.pth \
    --cache-dir "$CXR_CACHE_320" \
    --out submission/sub_20261019_ens6.csv \
    --test-csv "$CXR_DATA/cxr_first/test.csv" \
    --batch-size 32 --workers 4

验收：末行必须是 SUBMISSION OK，study 数 1,414，14,140 行。
脚本会打印每个 ckpt 的 size，**请把 stdout 完整留下**，我要看那 6 行。
不要加 --thresholds（阈值只影响 Macro-F1，判分是 Macro-AUC，加了会多一列语义未确认的 Gate）。

═══════════════════════════════
六、交付（缺一项算未完成）
═══════════════════════════════
1.  results/calibration_A04_swin384.json
2.  results/calibration_B04_swin320.json
3.  上面两条命令的完整 stdout（各存一个 .log）
4.  results/batch_20261019_a/<run_id>/metrics.json        8 份
5.  results/batch_20261019_a/<run_id>/val_pred.npz         8 份
6.  results/batch_20261019_a/<run_id>/train.log            8 份
7.  experiments/batch_20261019_a/SUMMARY.csv
8.  experiments/batch_20261019_a/state.json
9.  experiments/batch_20261019_a/FAILED.md
10. per_class_auc.csv（10 类 × 8 run，末列验证正例数）
11. submission/sub_20261019_ens6.csv + submission_meta.json + 它的 stdout
12. SHA256SUMS.txt（以上全部）

打包成一个 zip 交给**林子航**，不要放自己机器上报路径。
打包前逐个核对：zip 内哈希 == 服务器 sha256sum 输出。
原文件，不许摘抄、截图、"我算了一下是 0.79"。

═══════════════════════════════
七、红线
═══════════════════════════════
· 不改 src/、configs/、ops/ 下的任何文件。发现 bug 就报错，不要自己修。
· 不为了方便绕过任何检查（gate 失败就停，audit 可疑就停）。
· 不混分辨率。calibrate.py 和 make_submission.py 都只有一个 cache-dir，
  混进去会静默用错尺寸前向 —— 不报错、日志正常、数全是错的。
· 不要在报告里下技术结论（"说明集成有效"这类话不要写）。
  你只报数字、报通过/失败、报异常。结论由林子航下。
· 今天（10/18）已经提交过，不要触发任何上传。

═══════════════════════════════
八、交付时请顺带回答这四个问题（只报事实，不解释）
═══════════════════════════════
Q1 两份权重的三个数分别是多少？覆盖率（coverage）是多少？
Q2 命令 A 的 ①（官方 valid）与 ②（fold-0 原始）差多少？
Q3 命令 A 的 ③（test 配平）落在 0.77 还是 0.79 附近？
Q4 批次C 八个 run 的 macro_auc 与耗时，以及五个折之间的最大最小差。
```
