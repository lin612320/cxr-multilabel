# 交给黄建豪的作业单 · BioViL 重跑（fc 已剔除）+ 要 CSV

> 复制下面整段发给他。

---

你这次的定位又完全正确：自检用 1000 类参考模型，而真实训练模型是 10 类，
`strict=False` 只忽略缺失/多余键、不忽略形状不符，所以 1000 类 `fc` 直接撞崩。

已修（`fb7b496`），三处一起改：

1. 转换脚本**剔除 `fc.weight` / `fc.bias`** → 318 个纯主干键
2. 自检改用**真实的 10 类模型**（`nn.Linear(2048, 10)`）
3. `prepare_biovil.sh` 加产物版本校验（`conv_version=2` + 键数 318 + 无 fc），
   **集群上那个坏文件会被自动删掉重转**，不会复用

## 一、先给我两样东西（不用跑任何作业）

```bash
RES=<仓库根>/results/submit_20261022_a
ls -la $RES/
wc -l $RES/sub_20261022_4ens.csv
sha256sum $RES/sub_20261022_4ens.csv
cat $RES/bench4m.txt
```

把 **`sub_20261022_4ens.csv` 文件本身** + 上面几条命令的输出发我。
我要核对行数（必须 14,141）、哈希、概率范围，确认没问题你才上传。

如果 CSV 不在了，重跑一次第 1 件也行（15 分钟）：

```bash
bash experiments/submit_20261022_a/submit.sh
```

⚠️ **上传时文件名改成 `submission.csv`，其他一个字都不要动。**

## 二、然后重跑 BioViL（约 45 分钟）

```bash
cd <仓库根>
git fetch origin
git checkout main
git pull --ff-only
git log --oneline -1        # 必须是 fb7b496
```

```bash
bash experiments/batch_20261026_b/submit.sh
```

**提交前必须先看到这几行，缺一行就停下告诉我：**

```
✅ train.py 支持 init_from
✅ 转换脚本存在
✅ sha256 与 HF 官方 LFS oid 一致
⚠️ 旧转换产物不合格（320键/ver=0/fc=2个），重新转换...      ← 这行会出现，正常
已剔除 2 个分类头键：['fc.weight', 'fc.bias']
最终保存 318 个纯主干键
加载自检（用真实的 10 类模型）：
  覆盖 318/320 键
  missing(骨干) = 无
  unexpected    = 无
  ✅ BioViL-T 主干可以完整装进 10 类 resnet50
将执行（共 2 个，只应有两个 n0*）：
```

**判断要点：**

- 出现 **`已剔除 2 个分类头键`** → 新代码生效
- 看到 **`覆盖 320/320`**（而不是 318/320）→ 还是旧代码，停下
- 如果没出现「旧转换产物不合格」而是直接「已存在且校验通过」，说明文件已被更新过，也可以继续
- **`[FAIL]` 一律贴完整输出回来，不要绕过**

## 三、起来后 5 分钟确认

```bash
LOGDIR=<仓库根>/experiments/batch_20261026_b/logs
grep -h "init_from" $LOGDIR/*.log -A4
  # N2 必须是：missing(骨干) = 无 / unexpected = 无
grep -h "Traceback\|RuntimeError\|FileNotFoundError" $LOGDIR/*.log   # 必须无输出
```

**N2 的 `missing(骨干)` 不是「无」→ 立刻告诉我。**

## 四、纪律（不变）

1. **禁止修改 `src/` 任何文件**
2. **禁止改 `--array` / `--time` / `--dependency`**
3. **禁止改 `configs/` 里任何参数**
4. **禁止换下载源**，只许脚本里的 hf-mirror.com，且必须过 sha256
5. **不许手工删 `weights/biovil/biovil_t_resnet50.pth`** —— 脚本会自己判断要不要重转
6. 报错只回传 stderr，不许绕过、不许手工 sbatch

## 五、判据（你不用判断）

N1（ImageNet 对照）已经跑完，**官方 valid = 0.7838008**。

所以 N2 只有一个判断标准：

- **N2 ≥ 0.7918**（= N1 + 0.008）⇒ BioViL-T 有效，值得铺到 ConvNeXt / EffNetV2
- 0.7838 ~ 0.7918 ⇒ 和之前的 MoCo-CXR 一个量级，没用
- N2 < 0.7838 ⇒ 这条路判死

## 六、回传

```bash
B=<仓库根>
for r in $B/results/batch_20261026_b/n0*/; do
  n=$(basename "$r"); mkdir -p /tmp/pack26b/"$n"
  cp "$r"metrics.json "$r"val_pred.npz "$r"train.log /tmp/pack26b/"$n"/ 2>/dev/null
done
tar czf /tmp/batch26b_results.tar.gz -C /tmp/pack26b .
```

`n01` 已经跑过，如果能连同 `n01` 的三件套一起打包最好（我要做配对比较）。

## 七、预计时间

- 取 CSV：**几分钟**（若需重跑则 15 分钟）
- BioViL 重跑：**约 45 分钟**
