# ops/ — L2 执行侧运维包

这个目录是**交付给黄建豪（L2 / 学校 GPU）那一侧**的东西。它把「值班组」的规则写成可执行脚本，让 agent 变薄——agent 只需要会跑命令、看退出码，不需要自己判断。

## 为什么是脚本而不是提示词

❌ 给 agent 一段提示词："请检查环境是否满足要求" —— 它会用自己的判断，时好时坏
✅ 让 agent 跑 `python ops/scripts/gate.py --batch ...` —— 退出码 0 就继续，非 0 就把输出原样贴回来

**agent 的可靠性取决于它需要「判断」多少次。** 把校验写成脚本，判断次数就降到零。

配套的角色定义与提示词见 `docs/黄建豪Agent团队搭建提示词.md`。

## 目录

```
ops/
├── env.lock                 环境基线（首次交互后冻结）
├── scripts/
│   ├── common.py            共用工具：state.json 读写、md5、版本比较、退出码
│   ├── gate.py              门卫 —— 环境 / 数据 / 代码 三重校验
│   ├── run_batch.py         执行员 —— 按死规则逐 run 执行，处理崩溃与重试
│   ├── audit.py             审计员 —— 独立核对产物可信度
│   └── report.py            汇总员 —— 生成 SUMMARY.csv / FAILED.md
└── selftest/
    ├── env.lock             本地自检用（不含 GPU 规则）
    ├── stub_train.py        桩训练脚本，只用于自检
    └── run_selftest.py      端到端自检，19 项断言
```

## 退出码（agent 只认这个）

| 码 | 含义 | agent 该做什么 |
|---|---|---|
| 0 | 通过 | 继续下一步 |
| 1 | **校验不通过** | 产出 / 保留 `BLOCKED.md`，**停止，不要修复任何东西** |
| 2 | 用法错误 | 检查命令拼写 |
| 3 | **脚本自身异常** | **停下提问**，禁止自行修改脚本 |
| 4 | 审计发现可疑产物 | 正常完成，继续走 report.py |

退出码 1 和 3 的区别很重要：1 是「环境不合格」（合法结论），3 是「工具坏了」（必须上报）。

## 一次批次的完整流程

```bash
# 0. 拉取实验包
git fetch origin && git checkout main && git pull

# 1. 门卫：不通过就停
python ops/scripts/gate.py --batch experiments/batch_20261020_a
echo $?        # 0 = 放行；1 = 看 BLOCKED.md

# 2. 执行员：长任务，挂后台跑
nohup python ops/scripts/run_batch.py \
      --batch experiments/batch_20261020_a --gpus 0 \
      > ops/logs/runner.log 2>&1 &

# 3. 期间每 10–15 分钟看一次进展
tail -5 ops/logs/runner.log ; cat experiments/batch_20261020_a/state.json

# 4. 审计员：独立核对（必须是另一个 agent 实例）
python ops/scripts/audit.py --batch experiments/batch_20261020_a

# 5. 汇总员
python ops/scripts/report.py --batch experiments/batch_20261020_a

# 6. 回传（只能推 results/ 分支）
git checkout -b results/batch_20261020_a origin/main
git add results/ experiments/batch_20261020_a/SUMMARY.csv experiments/batch_20261020_a/FAILED.md
git commit -m "results: batch_20261020_a"
git push origin results/batch_20261020_a
```

## `src/train.py` 契约

`run_batch.py` 不认识 `train.py` 的内部实现，只认这个接口：

```
python src/train.py --config <yaml> --out <dir> --run-id <id> --data-split <path>

必须产出：
    <out>/train.log      每个 epoch 至少一行 "[epoch N/M] ..."
    <out>/metrics.json   含以下全部字段：
                            run_id, git_commit, config_md5, data_split_md5,
                            macro_auc, macro_f1, per_class_auc, epochs, minutes
    <out>/best.pth       最优权重

退出码 0 = 成功
```

⚠️ `[epoch N/M]` 这个标记是审计员核对「日志与 metrics 是否自洽」的依据。`train.py` 不遵守它，审计会直接判定 suspicious。

## 自检

没有 GPU、没装 torch、没有数据，也能完整验证这条流水线：

```bash
python ops/selftest/run_selftest.py
```

它用桩训练脚本造出四种情况，逐项断言：

| 用例 | 期望 |
|---|---|
| 正常批次 | 门卫放行（退出码 0），4 个 config 的 md5 被记录 |
| 数据切分 md5 不符 | 门卫拦住（退出码 1）并产出 `BLOCKED.md` |
| loss NaN | 执行员标记 `failed(nan)`，**不重试**，尝试 1 次 |
| CUDA OOM | 执行员标记 `failed(oom)`，**原样重试到上限**，尝试 3 次 |
| 篡改 metrics.json | 审计员抓出并标记 `suspicious`（退出码 4） |

**这套自检验证的不是「模型好不好」，而是「规则有没有被正确执行」。**
