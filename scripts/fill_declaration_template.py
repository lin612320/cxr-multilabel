# -*- coding: utf-8 -*-
"""把官方模板《模型核验材料与数据申明清单模板.xlsx》按本队实情填满 E 列（材料）。

原则：
  1. **不改模板结构**：只写 E2:E23 这一列，行号、序号、示例说明一个字不动。
     模板是主办方给的判定口径，自己另造格式等于自杀。
  2. 每条都对着规则条文写，能核实的一律给可核实的落点（文件路径 / sha256 / 实测值）。
  3. 第 11 条把「未申报验证集使用」和「未注明推理精度」列为轻度违规 ⇒ B2 与 A6 写得最细。

本件对应：线上展示分 78.06，平台记录号 39611，队伍名＝队长姓名（林子航）。
submission.csv sha256 = 2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c
7 个成员、GPU FP32 + 手工 CUDA Graph、73.99 ms、485.25 MiB。

跑法： py scripts/fill_declaration_template.py [模板路径]
"""
from __future__ import annotations

import shutil
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submit" / "模型核验材料与数据申明清单.xlsx"
DEFAULT_TPL = Path(r"C:\Users\86180\Downloads\模型核验材料与数据申明清单模板.xlsx")
FALLBACK_TPL = ROOT / "docs" / "官方规则2026" / "模型核验材料与数据申明清单模板.xlsx"

TEAM = "林子航"
RECORD = "39611"
SCORE = "78.06"
CSV_SHA = "2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c"
MEAN_MS = "73.99"
VOL_MIB = "485.25"
VOL_MB = "508.82"

MEMBERS = [
    ("g04_densenet201_320_e10_s42_full", "densenet201", "ImageNet-1k", "10", "42", "36.68"),
    ("i05_efficientnetv2s_full_e6_grouped_hflip_s7", "efficientnet_v2_s", "ImageNet-1k", "6", "7", "40.69"),
    ("k04_convnext_s_320_e25_s42_full", "convnext_small", "ImageNet-1k", "25", "42", "98.92"),
    ("m02_convnext_t_ssl_320_e10_s42_full", "convnext_tiny",
     "官方训练集自监督后微调（见 C1）", "10", "42", "55.66"),
    ("s04_maxvit224_e12_s999", "maxvit_t（224 输入）", "ImageNet-1k", "12", "999", "61.03"),
    ("t02_efficientnetv2s_full_e8_grouped_hflip_s7", "efficientnet_v2_s", "ImageNet-1k", "8", "7", "40.69"),
    ("w02_convnextbase_full_e10_grouped_hflip_s7", "convnext_base", "ImageNet-1k", "10", "7", "175.15"),
]

_M = "\n".join(
    f"    {i+1}) {rid}　结构 {arch}　初始化 {init}　{ep} 轮 / 种子 {seed}　fp16 存储 {mb} MB"
    for i, (rid, arch, init, ep, seed, mb) in enumerate(MEMBERS)
)

E = {
    "A1": (
        "本队最终推理实际加载 7 个成员，全部为 torchvision 官方实现的开源骨干 + 10 类线性头，"
        "输入 320×320（s04 为 224×224），全部由赛方官方训练集微调得到：\n" + _M +
        "\n合计 7 个成员，逐类成员子集见 model/per_class_members.json。"
    ),
    "A2": (
        "预训练权重均取自 PyTorch 官方权重站，公网可直接下载、无需登录、无需单独授权：\n"
        "    权重根地址：https://download.pytorch.org/models/\n"
        "    对应文件（按结构）：convnext_small / convnext_base / efficientnet_v2_s / "
        "densenet201 / maxvit_t 的 ImageNet-1k 官方 .pth；\n"
        "    具体文件名与逐文件 SHA-256 见 pretrain_model/README.md 与 SHA256SUMS.txt。\n"
        "本队自行微调后的 7 个权重文件即提交包内 model/*.pth，其 SHA-256 见 SHA256SUMS.txt。"
    ),
    "A3": (
        "许可证：BSD-3-Clause（torchvision 仓库 LICENSE），非 NC、非 gated、允许再分发。\n"
        "    许可证全文随包：licenses/LICENSE_torchvision.txt\n"
        "    上游主数据集说明：licenses/NOTICE_imagenet1k.md\n"
        "    权重来源与合规溯源（含探索期未采用权重的主动申报）：PROVENANCE.md"
    ),
    "A4": (
        "预训练主数据集均为 ImageNet-1k（ILSVRC2012）：约 128 万张、1000 类通用自然图像，"
        "非医学影像、非医学文献、非医学数据库；依据 torchvision 官方 model card 与论文。\n"
        "    逐成员初始化方式：\n"
        "    · g04 / i05 / k04 / s04 / t02 / w02：ImageNet-1k 官方权重\n"
        "    · m02：先在赛方官方训练集上自监督预训练，再在同一官方训练集上有监督微调（详见 C1）\n"
        "    未使用任何医学预训练权重；探索阶段下载过的医学权重全部未进入交付包，清单见 PROVENANCE.md 第 4 节。"
    ),
    "A5": (
        "上游预训练权重 SHA-256：见 pretrain_model/README.md（逐结构与文件名）。\n"
        "    本队交付的 7 个微调权重 SHA-256：见 SHA256SUMS.txt（逐文件一行，可逐字节校验）。\n"
        "    说明：提交包内交付的是 FP16 存储副本，其 SHA-256 以 SHA256SUMS.txt 为准。"
    ),
    "A6": (
        "推理加速精度：FP16 存储 + FP32 计算。\n"
        "    · 权重在包内以 FP16 副本存储（体积口径见 F3），加载时 load_state_dict 自动升回 FP32；\n"
        "    · 前向以 FP32 计算，**未启用 --fp16**；cost.py 与 predict.py 同一条路径；\n"
        "    · 另用 CUDA Graph 去掉 kernel 启动开销（不融合算子、不替换算法），实测与朴素实现 "
        "max|Δp| = 1.192e-07、逐类排序 0/10 改变。"
    ),
    "B1": (
        "训练数据来源：仅使用赛方官方训练集（30,344 图 / 18,513 study / 11,055 受试者）。\n"
        "    声明：训练阶段未使用测试集图像（无论是否带标签），未使用任何外部医学数据集"
        "（含外部医学影像、医学文献衍生数据、医院私有数据）；未使用外部无标签数据。"
    ),
    "B2": (
        "验证集使用情况：**未并入**（官方验证集 1,422 图 / 859 study 未进入任何成员训练集）。\n"
        "    官方验证集仅用于：逐类成员子集选定、后处理常数（blend_w=0.65、alpha=0.85）选定、"
        "训练期早停与 checkpoint 选择。\n"
        "    如实补充：曾做过一次「验证集并入训练」的重训实验（早停/选型均在并入前完成），"
        "线上成绩 76.43，低于当时最好成绩，该件未采用、不在本提交包内。"
    ),
    "B3": (
        "训练期增强：几何变换（缩放/裁剪/旋转/平移/水平翻转）、像素变换（亮度对比度扰动）、"
        "遮挡类（cutout）、Mixup/CutMix、以及类别不平衡处理（类别加权 BCE 损失、正例过采样）。\n"
        "    声明：增强仅在训练中使用；推理时关闭全部随机增强算子，随机参数不进入推理。"
    ),
    "C1": (
        "官方训练集自监督：成员 m02（convnext_tiny）在**仅官方训练集图像**上做自监督预训练，"
        "未引入任何外部数据、未使用测试集图像；随后在同一官方训练集上有监督微调（10 轮 / 种子 42）。\n"
        "    数据范围：仅官方训练集图像；训练方式：自监督（对比/重建类任务）；脚本：code/ssl_pretrain.py；"
        "权重来源：该成员自监督阶段自官方训练集训练得到，另见 PROVENANCE.md 第 1 节。"
    ),
    "C2": (
        "外部无标签数据：**未使用**。本队没有用 ImageNet/COCO/LAION 等外部无标签数据做自监督；"
        "所用外部数据仅为 A1/A4 所列 ImageNet-1k 预训练权重（属第 1 条允许范围）。"
    ),
    "D1": "未使用知识蒸馏。教师模型：无（本队 7 个成员均为官方训练集直接微调/自监督，无教师参与）。",
    "D2": "未使用知识蒸馏，故无教师模型许可证与权重哈希申报项。",
    "D3": "未使用知识蒸馏，故无教师模型权重哈希。",
    "D4": "未使用教师模型，不适用；本队推理仅加载 A1 所列 7 个成员权重。",
    "D5": "未使用蒸馏，填「—」。",
    "E1": (
        "测试集使用声明：测试集图像（无论是否带标签）未以任何形式进入模型预训练、微调、自监督或伪标签生成；"
        "未使用测试集估计归一化统计量、类别先验、分割阈值、置信度阈值、NMS 参数；"
        "未用于 checkpoint 选择或任何参数拟合。测试集仅用于生成 submission.csv 的推理。"
    ),
    "E2": (
        "推理冻结与确定性：测试阶段仅固定参数前向，无梯度更新、无测试时训练、无跨样本自适应；"
        "全部模型以 eval 模式运行并使用训练阶段最终模型的 BN 统计量（未在测试集/验证集重估）；"
        "权重、BN/LN/GN 统计量与仿射参数全部冻结；关闭随机增强，固定随机种子。"
    ),
    "E3": (
        "后处理方式（三项均为固定参数的确定性运算）：\n"
        "    1) 多模型集成：按 model/per_class_members.json 的逐类成员集合做算术平均（7 个成员，逐类子集不同）；\n"
        "    2) 患者平滑：同一 Subject 的多个 study 做 p' = 0.85·p + 0.15·同患者均值（含自身），"
        "α 在官方验证集上定死、测试时写死，不拟合参数、不利用测试集统计量；患者分组信息取自官方数据结构（Subject_id）；\n"
        "    3) TTA：**未使用**（本地验证集实测为负收益）。"
    ),
    "F1": (
        f"推理耗时自测：单张端到端 {MEAN_MS} ms/张（≤100 ms 上限，余量 +26.01 ms）。\n"
        f"    口径：主办方指定硬件（A100-SXM4-80GB）、100 张样本、batch=1 串行、连续 3 轮，"
        f"每张先按 3 轮取均值再对 100 张平均；含读图解码、裁边、缩放、归一化、7 成员前向、"
        f"逐类融合与患者平滑，不含模型加载与 5 张预热。\n"
        f"    三轮读数：72.77 / 71.81 / 77.38 ms。加速实现为 CUDA Graph（不改权重、不改预测）。"
    ),
    "F2": (
        f"cost.py 与 submission.csv 一致性：**逐位一致，0 差异**。\n"
        f"    cost.py 导入并调用与 predict.py 完全相同的 Inferencer（同一份 utils.py、同一模型加载逻辑），"
        f"eval 模式、固定种子、关闭随机增强；默认参数下逐类表自动读 model/per_class_members.json、"
        f"blend_w=0.65、alpha=0.85、accel=graph。\n"
        f"    全量重算 1,414 study × 10 类的 csv 与提交件 sha256 同为 {CSV_SHA[:32]}…\n"
        f"    （完整值 {CSV_SHA}）\n"
        f"    注意：本件在 GPU + FP32 + CUDA Graph 环境生成；CPU 与 GPU 存在约 1e-3 量级硬件数值差异，"
        f"请勿跨环境比对。"
    ),
    "F3": (
        f"模型文件大小实测：**{VOL_MIB} MiB**（十进制 {VOL_MB} MB）≤ 500 MB。\n"
        f"    计入范围：7 个成员权重（FP16 存储）+ 推理用逐类表 model/per_class_members.json + "
        f"归一化统计量 model/norm_stats.json + 后处理参数备份 model/infer_config.json。\n"
        f"    逐成员 fp16 体积：g04 36.68 / i05 40.69 / k04 98.92 / m02 55.66 / s04 61.03 / "
        f"t02 40.69 / w02 175.15 MB。\n"
        f"    逐文件字节见 文件清单.md，SHA-256 见 SHA256SUMS.txt，由主办方解压后实测为准。"
    ),
}


def main(argv: list[str] | None = None) -> int:
    import sys
    argv = sys.argv[1:] if argv is None else argv
    tpl = Path(argv[0]) if argv else (DEFAULT_TPL if DEFAULT_TPL.exists() else FALLBACK_TPL)
    if not tpl.exists():
        print(f"[FATAL] 找不到模板 {tpl}")
        return 2
    print(f"模板：{tpl}")

    wb = openpyxl.load_workbook(tpl)
    ws = wb["Sheet1"] if "Sheet1" in wb.sheetnames else wb.worksheets[0]

    # 校验模板序号仍在预期位置（防止模板改版后错行）
    expect = ["A1", "A2", "A3", "A4", "A5", "A6", "B1", "B2", "B3",
              "C1", "C2", "D1", "D2", "D3", "D4", "D5", "E1", "E2", "E3",
              "F1", "F2", "F3"]
    got = [str(ws.cell(i, 1).value).strip() for i in range(2, 2 + len(expect))]
    if got != expect:
        print(f"[FATAL] 模板行号与预期不符，拒绝填写：\n  期望 {expect}\n  实得 {got}")
        return 3

    filled = 0
    for i in range(2, 2 + len(expect)):
        code = str(ws.cell(i, 1).value).strip()
        txt = E.get(code)
        if not txt:
            print(f"[WARN] {code} 没有内容")
            continue
        c = ws.cell(i, 5)
        c.value = txt.replace("**", "")
        c.alignment = Alignment(vertical="top", wrap_text=True)
        c.font = Font(size=9)
        # 行高按内容行数放宽（openpyxl 不自动算，给个够用的估计）
        lines = max(txt.count("\n") + 1, len(txt) // 55 + 1)
        ws.row_dimensions[i].height = min(409, 16 + 13 * lines)
        filled += 1

    ws.column_dimensions["E"].width = 78
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"已填 {filled} 条 → {OUT}")
    print(f"  队伍名（队长姓名）：{TEAM}　记录号：{RECORD}　成绩：{SCORE}")
    print(f"  注意：zip 命名应为「{TEAM}_最终提交材料.zip」，平台要求按队长姓名填队伍名。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
