# -*- coding: utf-8 -*-
"""生成 `submit/模型核验材料与数据申明清单.xlsx`（附录 A 口径，对应线上 78.06 那件）

规则依据（逐条已核，见 docs/官方规则2026/参赛规则_全文.txt 与《补充说明》）：
  第 1 条      仅非医学开源权重；须提交名称/链接/许可证全文/上游数据说明/SHA-256   → A1–A5
  第 7 条      允许 FP16/INT8，**所用精度须在提交声明中注明**                     → A6 + C5
  第 8 条      实际加载权重+必要配套，解压后 ≤500MB，文件清单须随包提供             → C6 + D
  第 10 条     结果可复现；材料须随提交一并提供                                   → C8 + E
  第 11 条     轻度违规：未申报验证集使用、未注明推理精度 ⇒ 限期补正              → B3 + C5
  补充说明三(五) 蒸馏须申报教师哈希与许可证（本包无蒸馏）                          → B5
  补充说明四     官方训练集自监督允许，须申报数据范围/方式/权重来源                → B4
  补充说明七     患者平滑＝确定性聚合，允许                                       → C3
  补充说明九(二) 100~150ms 暂不认定+复测，仅允许精度/算子/量化/编译               → C7
  补充说明九(三) 复测 |Δp|≤1e-3 且不改二值判定与排序                             → E3

本件对应：线上展示分 **78.06**；submission.csv sha256
  2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c
7 个成员、GPU FP32 前向 + 手工 CUDA Graph、端到端 73.99 ms、体积 485.25 MiB。

跑法： py scripts/make_declaration_xlsx.py
"""
from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submit" / "模型核验材料与数据申明清单.xlsx"
TABLE = ROOT / "ops" / "perclass_s04.json"

SCORE_SHOW = "78.06"
SCORE_BACKEND = "0.7806"
RECORD_ID = "见平台记录（2026-11-13 提交的 GPU 复现件）"
SUBMIT_TIME = "2026-11-13"
CSV_SHA = "2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c"
LIMIT_MIB = 500.0
LIMIT_MS = 100.0
MEAN_MS = "73.99"
VOL_MB = 508.82
VOL_MIB = 485.25

#: 成员 → (结构, 初始化, 轮数/种子, fp16 实测 MB)。
#: fp16 列来自 2026-11-12 集群实测（results/measure_vol.log、final_vol.log），
#: 逐文件字节与 SHA-256 以 文件清单.md / SHA256SUMS.txt 为准。
MEMBERS = {
    "g04_densenet201_320_e10_s42_full":
        ("densenet201", "ImageNet-1k 官方权重（torchvision）", "10 / 42", 36.68),
    "i05_efficientnetv2s_full_e6_grouped_hflip_s7":
        ("efficientnet_v2_s", "ImageNet-1k 官方权重（torchvision）", "6 / 7", 40.69),
    "k04_convnext_s_320_e25_s42_full":
        ("convnext_small", "ImageNet-1k 官方权重（torchvision）", "25 / 42", 98.92),
    "m02_convnext_t_ssl_320_e10_s42_full":
        ("convnext_tiny", "官方训练集自监督（ssl_pretrain.py）后官方训练集微调", "10 / 42", 55.66),
    "s04_maxvit224_e12_s999":
        ("maxvit_t（224 输入）", "ImageNet-1k 官方权重（torchvision）", "12 / 999", 61.03),
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7":
        ("efficientnet_v2_s", "ImageNet-1k 官方权重（torchvision）", "8 / 7", 40.69),
    "w02_convnextbase_full_e10_grouped_hflip_s7":
        ("convnext_base", "ImageNet-1k 官方权重（torchvision）", "10 / 7", 175.15),
}

HDR_FILL = PatternFill("solid", fgColor="DDEBF7")
OK_FILL = PatternFill("solid", fgColor="E2EFDA")
WARN_FILL = PatternFill("solid", fgColor="FFF2CC")


def style(ws, widths: dict[str, int]) -> None:
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = HDR_FILL
        c.alignment = Alignment(vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=True)
    ws.freeze_panes = "A2"


def main() -> int:
    per = json.loads(TABLE.read_text(encoding="utf-8"))
    classes_of = {rid: [] for rid in MEMBERS}
    for cls, lst in per["per_class_members"].items():
        for rid in lst:
            if rid in classes_of:
                classes_of[rid].append(cls)

    wb = Workbook()

    # ---------------- 封面 ----------------
    ws = wb.active
    ws.title = "封面"
    ws.append(["项目", "内容"])
    for r in [
        ("赛项", "2026 第八届全国高校计算机能力挑战赛 · 人工智能挑战赛"),
        ("题目", "胸部 X 光多标签分类（CheXpert 10 类口径），主指标 study 级 Macro-AUC（只算 c1–c9）"),
        ("队伍名", "【待填】队伍名"),
        ("本包对应成绩（展示）", SCORE_SHOW),
        ("本包对应成绩（后台 4 位小数）", SCORE_BACKEND),
        ("平台记录号", RECORD_ID),
        ("提交时间", SUBMIT_TIME),
        ("submission.csv SHA-256", CSV_SHA),
        ("submission.csv 来源", "7 成员逐类集成；predict.py 在本包声明的推理环境下可逐位复算"),
        ("推理成员数", f"{len(MEMBERS)} 个（g04 / i05 / k04 / m02 / s04 / t02 / w02）"),
        ("模型体积（第 8 条，解压后实际加载文件字节）",
         f"{VOL_MIB} MiB（十进制 {VOL_MB} MB）≤ 500 MiB；权重以 FP16 存储副本交付"),
        ("单图耗时（第 7 条，本包默认命令自测）",
         f"{MEAN_MS} ms（100 张 / batch=1 / 连续 3 轮 / 含读图解码与后处理，A100-SXM4-80GB）"),
        ("推理精度（A6 / C5）", "权重 FP16 存储、前向 FP32 计算；加速手段为手工 CUDA Graph（kernel 不融合）"),
        ("复现环境（第 10 条）", "GPU（A100）+ FP32 前向 + CUDA Graph；与本包 submission.csv 逐位一致"),
        ("材料清单（附录 A）",
         "code/  model/  pretrain_model/  licenses/  cost.py  "
         "模型核验材料与数据申明清单.xlsx  PROVENANCE.md  文件清单.md  SHA256SUMS.txt  submission.csv"),
        ("关于历史 78.08", "该件为成品 csv 增减所得、无法由代码复算，已按第 9 条撤销，不作为本包对应成绩。"),
        ("关于 76.43 那次试验", "曾试「验证集并入训练」重训，线上 76.43（低于当时最好成绩），"
                          "该件未采用、不在本包内；本包 7 个成员的训练集不含官方验证集（见 B3）。"),
    ]:
        ws.append(list(r))
    style(ws, {"A": 34, "B": 110})

    # ---------------- A_预训练模型 ----------------
    ws = wb.create_sheet("A_预训练模型")
    ws.append(["序号", "名称", "规则依据", "成员 rid", "内容", "状态 / 证据"])
    for rid, (arch, init, ep_seed, mb) in MEMBERS.items():
        is_ssl = "ssl" in rid
        ws.append(["A1", "所用开源模型名称", "第 1 条", rid,
                   f"{arch}（torchvision 官方实现，ImageNet-1k 1000 类分类头）",
                   "已核实（torchvision 内置枚举）"])
        ws.append(["A2", "权重公开链接", "第 1 条", rid,
                   "https://download.pytorch.org/models/ 下该结构对应的官方 ImageNet-1k 权重；"
                   "具体文件名与完整 SHA-256 见 pretrain_model/README.md",
                   "公网可直接下载，无需登录或授权"])
        ws.append(["A3", "许可证全文", "第 1 条、附录 A", rid,
                   "BSD-3-Clause（torchvision 仓库 LICENSE，全文见 licenses/LICENSE_torchvision.txt）；非 NC、非 gated",
                   "全文已随包"])
        ws.append(["A4", "上游训练数据说明", "第 1 条", rid,
                   "预训练主数据集 = ImageNet-1k（ILSVRC2012，1000 类通用自然图像，约 128 万张，非医学）；"
                   f"本成员初始化方式：{init}；训练轮数/种子：{ep_seed}",
                   "非医学预训练；说明见 licenses/NOTICE_imagenet1k.md"])
        ws.append(["A5", "预训练模型权重 SHA-256", "第 1 条", rid,
                   "见 pretrain_model/README.md（上游权重）与 SHA256SUMS.txt（本包交付权重）",
                   "逐文件哈希随包"])
        ws.append(["A6", "推理加速精度", "第 7 条", rid,
                   "FP16 存储 / FP32 计算（权重为 FP16 副本，加载后升回 FP32 前向）；"
                   "另用 CUDA Graph 去掉启动开销，不改变数值",
                   "已声明；cost.py 未启用 --fp16"])
        ws.append(["—", "备注", "第 8 条", rid,
                   f"承担类别 {','.join(sorted(classes_of[rid]))}；fp16 存储体积 {mb:.2f} MB",
                   "自监督成员见 B4" if is_ssl else "—"])
    style(ws, {"A": 6, "B": 22, "C": 16, "D": 46, "E": 72, "F": 40})

    # ---------------- B_数据使用声明 ----------------
    ws = wb.create_sheet("B_数据使用声明")
    ws.append(["序号", "事项", "规则依据", "声明内容", "状态"])
    for r in [
        ("B1", "训练数据来源", "第 2 条",
         "仅使用赛方官方训练集（30,344 图 / 18,513 study / 11,055 受试者）。无任何外部数据。", "合规"),
        ("B2", "外部医学数据", "第 2 条、补充说明五",
         "未使用任何外部医学数据集、医学文献衍生数据或医院私有数据。探索阶段下载过的医学权重"
         "全部未进入交付包（逐项见 PROVENANCE.md 第 4 节）。", "合规"),
        ("B3", "验证集使用（第 11 条明列的申报项）", "第 3 条、第 11 条",
         "本包 7 个成员的训练集不含官方验证集（1,422 图 / 859 study）。官方验证集仅用于："
         "逐类成员子集的选定、后处理常数（blend_w=0.65、alpha=0.85）的选定、以及训练期早停。"
         "补充如实说明：曾做过一次「验证集并入训练」的重训实验，线上 76.43，低于当时最好成绩，"
         "该件未采用、不在本包内。", "已申报"),
        ("B4", "官方训练集自监督", "补充说明四",
         "成员 m02（convnext_tiny）在官方训练集上做自监督预训练（code/ssl_pretrain.py），"
         "未引入任何外部数据、未使用测试图；随后在同一官方训练集上有监督微调。", "已申报"),
        ("B5", "知识蒸馏", "补充说明三",
         "本包 7 个成员均未使用知识蒸馏，无教师模型参与训练或推理，故无教师权重申报项。", "合规"),
        ("B6", "伪标签", "第 5 条", "未生成、未使用任何伪标签。", "合规"),
        ("B7", "测试集使用", "第 5 条",
         "测试图仅用于生成 submission.csv 的推理，未进入训练/微调/自监督/伪标签；"
         "未用测试集估归一化统计量、类别先验、阈值或任何后处理参数。", "合规"),
        ("B8", "数据增强", "第 4 条",
         "训练期使用几何变换、像素变换、Mixup/CutMix、类别加权损失等；推理期关闭全部随机增强。", "合规"),
        ("B9", "合成数据", "补充说明四/五",
         "曾评估类别条件扩散模型合成图（仅用官方训练集训练），因生成质量不足未用于任何训练；"
         "合成图未进入交付权重。", "如实说明"),
    ]:
        ws.append(list(r))
    style(ws, {"A": 6, "B": 30, "C": 20, "D": 96, "E": 14})

    # ---------------- C_推理与环境 ----------------
    ws = wb.create_sheet("C_推理与环境")
    ws.append(["序号", "事项", "规则依据", "声明内容", "状态"])
    for r in [
        ("C1", "多模型集成", "第 6 条",
         f"推理时实际加载 {len(MEMBERS)} 个固定权重，按 model/per_class_members.json 的逐类成员集合做算术平均；"
         "无可学习参数、无跨样本自适应。", "允许"),
        ("C2", "TTA", "第 6 条",
         "未使用 TTA（本地验证集实测为负收益），出件与计时路径均不做翻转/多裁剪平均。", "已声明"),
        ("C3", "患者平滑", "补充说明七(一)",
         "同一 Subject 的多个 study 做确定性加权聚合：p' = 0.85·p + 0.15·同患者均值(含自身)。"
         "α 在官方验证集上定死、测试时写死，不拟合参数、不利用测试集统计量。", "允许"),
        ("C4", "BN/LN/GN 统计量", "第 6 条、补充说明八",
         "全部模型以 eval 模式推理，使用训练阶段最终模型的 BN 统计量并冻结；未在测试集/验证集上重估。",
         "合规"),
        ("C5", "推理精度（第 11 条明列的申报项）", "第 7 条、A6",
         "权重 FP16 存储、前向 FP32 计算；未启用 --fp16，GPU 上以 FP32 计算。", "已声明"),
        ("C6", "模型体积", "第 8 条",
         f"model/ 实测 {VOL_MIB} MiB（十进制 {VOL_MB} MB）≤ 500 MiB，含推理用逐类表与归一化统计量。"
         "逐文件字节见 文件清单.md，SHA-256 见 SHA256SUMS.txt。", "合规"),
        ("C7", "单图推理耗时", "第 7 条、补充说明九(二)",
         f"本包默认命令自测 {MEAN_MS} ms（100 张 / batch=1 / 连续 3 轮 / 含解码与后处理，A100-SXM4-80GB）。"
         "加速手段为手工 CUDA Graph：录制原 eager kernel 序列后重放，不融合算子、不替换算法，"
         "数值与朴素实现一致（实测 max|Δp| = 1.192e-07），符合九(三)对复测件的一致性要求。", "≤100 ms"),
        ("C8", "可复现", "第 10 条、门槛 3/4",
         "predict.py 与 cost.py 共用同一 Inferencer；默认命令下全量重算与 submission.csv 逐位一致"
         f"（sha256 同为 {CSV_SHA}）。", "0 差异"),
        ("C9", "推理环境声明（重要）", "第 10 条",
         "本包 submission.csv 是在 GPU（A100）+ FP32 + CUDA Graph 环境下生成的。请在相同环境下复算；"
         "CPU 与 GPU 之间存在约 1e-3 量级硬件数值差异（TF32 与 kernel 实现不同），"
         "跨环境比对会得到「不一致」的假结论。详见 E_复现环境。", "已声明"),
    ]:
        ws.append(list(r))
    style(ws, {"A": 6, "B": 26, "C": 20, "D": 96, "E": 14})

    # ---------------- D_文件清单 ----------------
    ws = wb.create_sheet("D_文件清单")
    ws.append(["路径", "说明", "规则依据", "状态", "SHA-256 / 字节"])
    for r in [
        ("submission.csv", f"本包对应提交文件（线上 {SCORE_SHOW}）", "附录 A", "已就位", CSV_SHA),
        ("模型核验材料与数据申明清单.xlsx", "本文件", "附录 A", "已就位", "—"),
        ("cost.py", "耗时测试脚本（第 7 条口径，调用与 predict.py 相同的推理函数）", "第 7 条", "已就位", "见 SHA256SUMS.txt"),
        ("code/predict.py", "推理主入口（从原始图片重算 csv）", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("code/utils.py", "预处理 / 权重装载 / 逐类融合 / 患者平滑 / CUDA Graph 重放", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("code/model.py", "结构构建", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("code/train.py", "训练脚本", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("code/dataset.py", "训练期数据读取", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("code/ssl_pretrain.py", "m02 的官方训练集自监督脚本", "补充说明四", "已就位", "见 SHA256SUMS.txt"),
        ("code/requirements.txt", "依赖清单", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("model/norm_stats.json", "归一化统计量（训练集统计量）", "第 6 条", "已就位", "见 SHA256SUMS.txt"),
        ("model/per_class_members.json", "逐类成员表", "第 8 条", "已就位", "见 SHA256SUMS.txt"),
        ("model/infer_config.json", "后处理参数备份（人读）", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("licenses/LICENSE_torchvision.txt", "上游权重许可证全文", "第 1 条、附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("licenses/NOTICE_imagenet1k.md", "上游主数据集说明", "第 1 条", "已就位", "见 SHA256SUMS.txt"),
        ("PROVENANCE.md", "权重来源与合规溯源（含未采用权重的主动申报）", "第 1/11 条", "已就位", "见 SHA256SUMS.txt"),
        ("pretrain_model/README.md", "预训练权重来源与校验方法（不放本体）", "附录 A", "已就位", "见 SHA256SUMS.txt"),
        ("文件清单.md", "体积逐文件清单", "第 8 条", "已就位", "见 SHA256SUMS.txt"),
        ("SHA256SUMS.txt", "全部文件校验和", "附录 A", "已就位", "—"),
    ]:
        ws.append(list(r))
    for rid in MEMBERS:
        ws.append([f"model/{rid}.pth", "成员权重（FP16 存储）", "第 8 条", "已就位", "见 SHA256SUMS.txt"])
    style(ws, {"A": 50, "B": 52, "C": 16, "D": 12, "E": 70})

    # ---------------- E_复现环境 ----------------
    ws = wb.create_sheet("E_复现环境")
    ws.append(["序号", "事项", "实测 / 依据", "结论"])
    for r in [
        ("E1", "本包出件环境", "GPU（A100-SXM4-80GB）+ FP32 前向 + 手工 CUDA Graph", "复算请用相同环境"),
        ("E2", "默认命令即可复现",
         "cost.py 不带任何参数时：逐类表自动读 model/per_class_members.json、"
         "blend_w=0.65、alpha=0.85、accel=graph", "与 submission.csv 逐位一致（0 差异）"),
        ("E3", "CUDA Graph 的数值一致性",
         "7 个成员全部捕获成功；graph 组 vs 朴素组 max|Δp| = 1.192e-07，超 1e-3 元素 0，"
         "逐类排序不同 0/10", "满足补充说明九(三)"),
        ("E4", "为什么不用 torch.compile",
         "compile 组 77.83 ms 虽达标，但 max|Δp| = 1.483e-03、8/10 个类排序改变（对 100 张计时图）",
         "若采用会违反九(三)，故弃用"),
        ("E5", "CPU 与 GPU 的差异（重要）",
         "同代码同权重、CPU FP32 与 GPU FP32 之间约 1.4e-3 量级差异（TF32 与 kernel 实现不同）；"
         "历史上一份 78.06 的 csv 是在 CPU 上出的，在 GPU 上复算会得到 2.175e-03 的差",
         "本包统一在 GPU 上生成与复算；跨环境比对无效"),
        ("E6", "体积口径",
         f"model/ = {VOL_MIB} MiB（十进制 {VOL_MB} MB）；规则写 500MB 未标单位，两种口径一并列出",
         f"按 MiB 判 {VOL_MIB} ≤ 500"),
        ("E7", "耗时口径",
         f"{MEAN_MS} ms（100 张 / batch=1 / 连续 3 轮 / 含解码与后处理；每张先 3 轮均值再对 100 张平均）",
         f"≤ {LIMIT_MS:.0f} ms"),
    ]:
        ws.append(list(r))
    style(ws, {"A": 6, "B": 30, "C": 96, "D": 34})

    # ---------------- 成员体积表 ----------------
    ws = wb.create_sheet("成员体积表")
    ws.append(["成员 rid", "承担类别", "fp16 存储 MB", "累计 MB", "备注"])
    acc = 0.0
    for rid, (_a, _i, _es, mb) in MEMBERS.items():
        acc += mb
        note = "自监督成员，见 B4" if "ssl" in rid else ""
        if rid in per["per_class_members"].get("c10", []):
            note = (note + "；" if note else "") + "c10 不参与评分"
        ws.append([rid, ",".join(sorted(classes_of[rid])), round(mb, 2), round(acc, 2), note])
    ws.append(["合计", "", round(acc, 2), round(acc, 2),
               f"{VOL_MIB} MiB ≤ 500 MiB，{'合规' if VOL_MIB <= LIMIT_MIB else '超限'}"])
    for c in ws[ws.max_row]:
        c.font = Font(bold=True)
        c.fill = OK_FILL if VOL_MIB <= LIMIT_MIB else WARN_FILL
    style(ws, {"A": 46, "B": 24, "C": 14, "D": 12, "E": 40})

    wb.save(OUT)
    print(f"已生成 {OUT}")
    print(f"  成员 {len(MEMBERS)} 个，fp16 合计 {acc:.2f} MB = {VOL_MIB} MiB")
    print(f"  对应成绩 {SCORE_SHOW}，csv sha256 {CSV_SHA[:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
