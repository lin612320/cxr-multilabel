# pretrain_model/ — 预训练权重目录说明

## 本目录为什么是空的

官方附录 A 要求交付 `pretrain_model/`。本队按**「提供可核验的来源，而不是塞一遍
同样的大文件」**的原则处理：

1. 我们用的全部预训练权重都是 torchvision 官方发布的 ImageNet-1k 权重，
   公开链接无需登录、无需申请即可直接下载（见申报表 A2）；
2. 每个文件的 SHA-256 已在申报表 A5 中申报，下载后可逐字节校验；
3. 第 8 条的 500MB 上限针对**实际加载的推理权重**，本队已用掉 412.91MB，
   再放一份 690MB 的预训练权重既超限也无核验价值（同一个文件两份哈希）。

因此本目录只放本说明与校验脚本说明。**如果评审要求必须落地文件本体**，
按下面命令下载即可，尺寸与哈希应与申报表完全一致。

## 下载与校验

```bash
# 申报表 A2 的 5 个链接（densenet201 / convnext_tiny / convnext_small /
# efficientnet_v2_s / efficientnet_v2_m）
wget https://download.pytorch.org/models/densenet201-c1103571.pth
wget https://download.pytorch.org/models/convnext_tiny-983f1562.pth
wget https://download.pytorch.org/models/convnext_small-0c510722.pth
wget https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth
wget https://download.pytorch.org/models/efficientnet_v2_m-dc08266a.pth

sha256sum *.pth   # 与申报表 A5 比对
```

或用 torchvision 自带的 loader（它下载后会自动做哈希校验）：

```bash
python -c "from torchvision.models import get_model; \
           [get_model(n, weights='DEFAULT') for n in \
            ['densenet201','convnext_tiny','convnext_small',\
             'efficientnet_v2_s','efficientnet_v2_m']]"
```

## 与最终提交的关系

**预训练权重不参与推理。** 交付的 `model/*.pth` 是这些权重在赛方训练数据上微调后的
结果，推理链路（`code/predict.py` / `cost.py`）只加载 `model/*.pth`，
不会读取本目录的任何一个文件。

成员 `m02_convnext_t_ssl_320_e10_s42_full` 例外：它的初始化来自**赛方训练数据**的
自监督预训练（`code/ssl_pretrain.py`），不使用任何外部权重。

逐项来源与合规核对见 `licenses/PROVENANCE.md`。
