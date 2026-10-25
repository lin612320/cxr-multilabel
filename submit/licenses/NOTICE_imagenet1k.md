# 上游训练数据说明：ImageNet-1k

对应申报表 A4（规则第 1 条：以**预训练主数据集**判定是否为医学数据）。

## 1. 主数据集

| 项 | 值 |
|---|---|
| 名称 | ImageNet-1k（ILSVRC2012 分类子集） |
| 训练集规模 | 1,281,167 张 |
| 验证集规模 | 50,000 张 |
| 类别数 | 1,000 类 |
| 内容 | 日常物体、动物、植物、场景、交通工具等**通用自然图像** |
| 是否含医学影像 | **否**（无 X 光、CT、MRI、病理切片） |
| 获取方式 | 公开发布，注册后免费下载，非商业/学术均可使用 |

## 2. 上游论文与 model card

- Deng J. et al., *ImageNet: A Large-Scale Hierarchical Image Database*, CVPR 2009
- Krizhevsky A. et al., *ImageNet Classification with Deep Convolutional Neural Networks*, NeurIPS 2012
- Liu Z. et al., *A ConvNet for the 2020s*, CVPR 2022（ConvNeXt）
- Tan M., Le Q., *EfficientNetV2: Smaller Models and Faster Training*, ICML 2021
- Huang G. et al., *Densely Connected Convolutional Networks*, CVPR 2017

官方 model card 与权重清单：
- https://pytorch.org/vision/stable/models.html
- https://github.com/pytorch/vision/tree/main/torchvision/models

## 3. 本队的使用方式

1. 用 torchvision `weights="DEFAULT"` 拿 ImageNet-1k 预训练权重；
2. 换掉 1000 类分类头为 10 类（胸部 X 光多标签），在赛方提供的训练数据上
   **有监督微调**（规则第 2 条允许）；
3. 全程未使用任何外部医学数据集做预训练、继续预训练、自监督预训练或伪标签。

## 4. 与本赛题的关系

本赛题输入为胸部 X 光片，与 ImageNet-1k 的图像域差异很大 —— 这是有意为之：
规则第 1 条要求的是**非医学**开源权重，ImageNet-1k 正是最标准的合规初始化。
实测该初始化比随机初始化在本地验证集高约 +0.011（见 `reports/`）。

## 5. 引用与合规

ImageNet 数据本身不受本队再分发（我们**不打包**任何 ImageNet 图像）。
交付目录 `pretrain_model/` 只放本说明与哈希清单，不放权重文件本体 ——
权重通过申报表 A2 的公开链接下载即可，且下载地址无需登录。
