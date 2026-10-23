# 合规集成：干净成员清单（17 个）

> 依据 `10.23作业/合规审计_违规清单与处置_20261023.md`
> 规则：只用 ImageNet 或**官方训练数据自监督**初始化的成员。
> 排除：任何 `init_from: weights/{biovil,xrv,mocoxr}*`、任何 `resample: test_matched`、
>       以及它们的蒸馏学生。
>
> 这份清单给 `scripts/collect_member_probs.py --run-ids` 用，也给归档用。
> **加入了新的干净成员就往下追加，不要删旧的**（删了历史提交就复现不了）。

## 机器可读清单（submit.sh 会拿它和 job_infer.sh 的数组比对）

下面 BEGIN/END 之间必须是**纯 run_id、一行一个**，不要加注释或表格。
`submit.sh` 会数这里的行数，和 `job_infer.sh` 里 MEMBERS 数组的个数对不上就拒交。

```
# MEMBERS-BEGIN
g01_effv2s_320_e10_s7_full
g02_effv2s_320_e10_s42_full
g03_densenet121_320_e10_s7_full
g04_densenet201_320_e10_s42_full
g06_swinv2t_320_e10_s7_full
h01_densenet121_384_e10_s7_full
h02_effv2s_384_e10_s42_full
h03_convnext_t_384_e10_s7_full
k01_convnext_t_320_e25_s7_full
k02_effv2s_320_e25_s42_full
k03_densenet201_320_e25_s42_full
k04_convnext_s_320_e25_s42_full
f01_convnext_t_320_e10_s7_full
f02_convnext_s_320_e10_s42_full
n01_resnet50_imagenet_320_e10_s7_full
m01_convnext_t_ssl_320_e10_s7_full
m02_convnext_t_ssl_320_e10_s42_full
# MEMBERS-END
```

## 说明表（给人看的，程序不解析）

| run_id | 架构 | 分辨率 | 备注 |
|---|---|---|---|
| g01_effv2s_320_e10_s7_full | efficientnet_v2_s | 320 | |
| g02_effv2s_320_e10_s42_full | efficientnet_v2_s | 320 | |
| g03_densenet121_320_e10_s7_full | densenet121 | 320 | 最省算力的档位 |
| g04_densenet201_320_e10_s42_full | densenet201 | 320 | 当前 77.30 提交成员，干净 |
| g06_swinv2t_320_e10_s7_full | swin_v2_t | 320 | |
| h01_densenet121_384_e10_s7_full | densenet121 | 384 | 需要用 v1_384 缓存 |
| h02_effv2s_384_e10_s42_full | efficientnet_v2_s | 384 | 需要用 v1_384 缓存 |
| h03_convnext_t_384_e10_s7_full | convnext_tiny | 384 | 需要用 v1_384 缓存 |
| k01_convnext_t_320_e25_s7_full | convnext_tiny | 320 | 当前 77.30 提交成员，干净 |
| k02_effv2s_320_e25_s42_full | efficientnet_v2_s | 320 | e25 长训 |
| k03_densenet201_320_e25_s42_full | densenet201 | 320 | e25 长训 |
| k04_convnext_s_320_e25_s42_full | convnext_small | 320 | e25 长训 |
| f01_convnext_t_320_e10_s7_full | convnext_tiny | 320 | |
| f02_convnext_s_320_e10_s42_full | convnext_small | 320 | |
| n01_resnet50_imagenet_320_e10_s7_full | resnet50 | 320 | 纯 ImageNet，无任何外部权重 |
| m01_convnext_t_ssl_320_e10_s7_full | convnext_tiny | 320 | 官方训练数据自监督（答疑 #22 明确允许） |
| m02_convnext_t_ssl_320_e10_s42_full | convnext_tiny | 320 | 同上 |

## 被排除的（不要再用）

| run_id | 原因 |
|---|---|
| n02_resnet50_biovil_320_e10_s7_full | BioViL-T 医学权重 |
| o01/o02/o03_resnet50_biovil_* | BioViL-T 医学权重 |
| q01/q02_resnet50_biovil_384_* | BioViL-T 医学权重 |
| f04_resnet50_moco_320_e10_s7_full | MoCo-CXR 医学权重 |
| r01–r04_densenet121_xrv*/mocoxr_* | torchxrayvision / MoCo-CXR 医学权重 |
| f03_swin_t_320_e14_s42_rs_full | `resample: test_matched`（用测试集分布加权训练） |
| g05_swinv2t_320_e14_s42_rs_full | 同上 |
| i01–i04_*_distill5_* | 蒸馏 teacher 含 f03(test_matched) 与 f04(MoCo) |
| j01–j05_*_distill6_* | 蒸馏 teacher 含 f03(test_matched) |
| o04/q02/q04_*_distill*_* | 蒸馏 teacher 含 n02(BioViL) |
| 01–10_*_rs_* / 08_dn121_xrv_*_rs / 04_resnet50_moco_*_rs | test_matched 或医学权重 |
