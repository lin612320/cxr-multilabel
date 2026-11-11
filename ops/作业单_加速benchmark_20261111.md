# 作业单 · 加速 benchmark：7 员能否压到 ≤100 ms（2026-11-11）

## 0. 命令

```bash
source ~/projects/cxr-multilabel/experiments/batch_20261019_a/l2_paths.env
cd ~/projects/cxr-multilabel && git pull --ff-only

bash -n ops/run_bench.sh

sbatch -p Students --gres=gpu:A100:1 -c 4 --mem=16G --time=1:00:00 \
  -J bench --chdir=/home/scc/pb24010438/projects/cxr-multilabel \
  --wrap="bash ops/run_bench.sh"
```

一轮 30-45 分钟。**纯测量：不训练、不出件、不消耗提交次数。**

## 1. 规则依据（这是整件事的前提）

《补充说明》（2026-10-27）第九条：

- **（二）**「单张平均耗时以主办方在指定硬件上复测的 3 轮均值为准，**不一刀切直接取消资格**……
  平均耗时 ≤100ms 的，成绩正常认定；**100ms＜平均耗时≤150ms（明显超限）的，成绩暂不认定，
  允许限期优化后复测一次，复测达标予以认定**……
  **复测仅允许优化推理实现（精度、算子、量化、编译），不得更换已提交模型权重或改变预测结果**。」
- **（三）**「复测时允许因精度优化导致的概率值变化在 **|Δp|≤1e-3** 且不改变二值判定和排序的前提下通过。」

⇒ 编译、算子融合、多流调度都在允许范围内，前提是**输出不能变**（|Δp|≤1e-3、排序不变）。

## 2. 要测什么

78.06 那件 = 7 员，朴素实现约 **149 ms**（118.5 前向 + 30.6 解码），正落在灰区边缘。
本机实测普遍比估算低（X5P 估 99.7 / 实测 83.49），所以**真实值必须先量出来**。

四组，每组都按官方口径（100 张 × batch=1 × 连续 3 轮，含解码到出结果）：

| 组 | 做法 | 预期 |
|---|---|---|
| **A_base** | Inferencer 默认路径（现状） | 约 149 ms（基准） |
| **B_compile** | `torch.compile(mode="reduce-overhead")`（自动 CUDA Graph） | 1.5~2.5× |
| **C_multistream** | 4 条 CUDA stream 并发跑成员，权重不动 | 前向 118→30~40 ms |
| **D_compile_ms** | B + C | 叠乘 |

**为什么有空间**：7 员串行前向 118.5 ms，平均每个 17 ms，而它们吃满 A100 只要 2~5 ms/张
⇒ batch=1 时 GPU 利用率仅 15~25%，时间主要耗在 kernel launch 与访存等待上。

## 3. 一致性必须一起带回

每组都比对「每成员每图 10 类概率」与 A 的差：
`max|Δp|`、超 1e-3 容差的张数、**排序是否完全相同**。

判据：**端到端 ≤100 ms 且 max|Δp|≤1e-3 且排序不变** ⇒ 用那个实现重出一件同权重的件交上去
（那就是合规且认定得住的 78 分）。否则四组都 >100 ms ⇒ 这条路判死，退回 5 员 77.32。

## 4. 回传格式

```
## 前置
7 个成员的 ✅ 清单（文件名 + 字节）；计时图 pictures_100 / pictures_5 张数

## 计时（日志里 [bench] 开头的行原样贴）
A_base       前向= 解码= 端到端= PASS/OVER
B_compile    同上
C_multistream 同上
D_compile_ms 同上

## 一致性
每组相对 A：max|Δp|= 超 1e-3 张数= 排序同=

## 结论行
最快端到端 = ms ；有没有方案 ≤100ms =

## 附
results/bench_speedup_summary.txt 全文
results/bench_speedup.log
results/bench_speedup.json（字节 + sha256）
```

## 5. 2026-11-11 修订（黄建豪提出的三处，全部成立，已改）

| # | 问题 | 修法 |
|---|---|---|
| 1 | **门卫必 BLOCKED**：78.06 那件的 7 员在 `submit/model_s04`（s04 软链指向 results 下的 best.pth），不在 `submit/model`（那里是换 s04 之前的 k01 版） | `MO` 改为 `submit/model_s04`；门卫区分「缺文件」和「断链」，并把 `readlink -f` 的真实路径打出来 |
| 2 | **口径致命**：上一版 `torch.stack(pre[s])` 把 100 张拼成 **batch=100** 再除以 100 —— 量的是吞吐，不是 batch=1；而这轮要验证的恰恰是 batch=1 的 launch/访存受限，那个数会**虚假达标** | 重写 `run_batch1()`：**逐张** 解码 → 裁边 → resize → 上卡 → batch=1 前向；计时区间覆盖 decode+preprocess+forward，除以 100；一致性也在 batch=1 逐张输出上比 |
| 3 | JSON 缺成员 bytes/sha256 | `out` 增加 `member_meta`（含软链、真实路径、字节、sha256） |

本地已验（不是只看代码）：用假 infer 跑 `run_batch1`（3 张真图、1 个假成员），
`net` 收到的 batch 尺寸序列是 `[1, 1, 1]`、输出 `(3,10)` —— 确认真的是逐张 batch=1。


## 5.5 第二次修订（四组全挂之后，`d6efb8a` + 本轮）

黄建豪重跑后 `results={}` —— 四组全挂。根因是我 bench 脚本的两处错：

| 错 | 现象 | 修法 |
|---|---|---|
| **漏 `half()`** | `RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor)` —— 模型在 `Inferencer.load()` 里已 `model.half()`，我却喂 float32 | `run_batch1` 改为**直接复用 `infer._forward_tensor()`**（fp16 half + autocast + sigmoid，正是 predict.py / cost.py 的同一条推理函数） |
| **误用 softmax** | 多标签任务必须 sigmoid；softmax 强制 10 类概率和为 1，概率全错 | 同上，交由 `_forward_tensor` 处理，脚本里不再手写激活 |

**顺带查出的第三处隐患（这轮一并修了）**：基线原来固定 `fp16=True`，而 **78.06 那件实际是 `fp16=False`（fp32）出的**
（见 round2 报告）—— 用 fp16 当基线会**低估**真实耗时。现在基线强制 fp32，并另列 fp16 作为
「精度优化」候选（规则允许降精度，但要验证 |Δp|≤1e-3）。

### 现在的五组

| 组 | 精度 | 做法 |
|---|---|---|
| **A32_base** | fp32 | 现状（**与出件同精度，这是真正要对标的数**） |
| B32_compile | fp32 | `torch.compile(reduce-overhead)` |
| C32_multistream | fp32 | 4 条 CUDA stream 并发成员 |
| A16_base | fp16 | 仅降精度的候选（须验 |Δp|≤1e-3 且排序不变） |
| B16_compile | fp16 | 降精度 + 编译 |

### 两处已知偏差（写进 json 的 `caliber`，不藏）

1. **未计入 study 聚合 / blend / alpha 的融合开销**（numpy 级，预计 <1 ms）；
2. `_forward_tensor` 内部每张 `.cpu().numpy()` 会同步，**会低估多流并行的收益**——
   也就是说多流组若已经 ≤100 ms，真实实现只会更快，不会被高估。

### 本地已验

- 源码断言：无手写 `softmax` / `half()`；基线确实是 `fp16=False`；
- 假 infer 跑 `run_batch1`（3 张真图）：`_forward_tensor` 调用 3 次、每次 batch=1、输出 `(3,10)`；
- 五组齐全；`bash -n ops/run_bench.sh` rc=0。

## 6. 红线

- ❌ 不改 `submit/model/` 任何权重、不改 `ops/perclass_s04.json`
- ❌ 不用 `--draft` 或任何改变输入像素的手段（实测已否决：320 输入最大差 131 灰度级）
- ❌ 本轮不提交任何 csv
- ⚠️ `torch.compile` 若编译失败/超时，把该组记失败跳过，继续跑其余组，不要卡住
