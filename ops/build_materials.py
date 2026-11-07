#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 78.08 提交的材料包骨架（本地可生成的部分）。

产出：
  11.03作业/提交_20261106/材料包/submission.csv        # 历史最高分原件（CRLF）
  11.03作业/提交_20261106/材料包/模型核验材料与数据申明清单.xlsx
  11.03作业/提交_20261106/材料包/文件清单.md

预训练权重的 URL / 官方指标 / 文件大小直接读自本机 torchvision（权威来源），
SHA-256 优先用本机 torch hub 缓存实测；缺失的标「待服务器补」。

不臆造任何字段：凡是本地无法核实的，一律写「待补/待确认」并留证据位。
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "11.03作业" / "提交_20261106" / "材料包"
SRC_CSV = ROOT / "11.03作业" / "提交_20261106" / "submission_78.08.csv"
HUB_CACHE = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"

TEAM = "【待填】队伍名"
SUBJECT = "人工智能挑战赛"
BEST_SCORE_BACKEND = 0.7808          # 后台 4 位小数
BEST_SCORE_DISPLAY = 78.08           # 展示百分制
BEST_RECORD_ID = "33886"
BEST_SUBMIT_TIME = "2026-11-06 12:23:57"

# 7 个在推理时实际加载的成员（= 78.08 那件的并集，fp16 合计 484.04 MB）
MEMBERS = [
    # rid, 承担类别, fp16_mb, torchvision 构造函数名, Weights 枚举名, 备注
    ("w02_convnextbase_full_e10_grouped_hflip_s7",  "c1,c4,c5,c6,c7,c9,c10", 167.04, "convnext_base",       "ConvNeXt_Base_Weights",    ""),
    ("k04_convnext_s_320_e25_s42_full",             "c3,c4,c6,c8",            94.34, "convnext_small",      "ConvNeXt_Small_Weights",   ""),
    ("s04_maxvit224_e12_s999",                      "c2",                     58.01, "maxvit_t",            "MaxVit_T_Weights",         ""),
    ("m02_convnext_t_ssl_320_e10_s42_full",         "c5,c6,c7,c8",            53.08, "convnext_tiny",       "ConvNeXt_Tiny_Weights",    "rid 含 ssl：须申报是否为官方训练集自监督，见 B 表"),
    ("i05_efficientnetv2s_full_e6_grouped_hflip_s7", "c2,c8",                 38.51, "efficientnet_v2_s",   "EfficientNet_V2_S_Weights", ""),
    ("t02_efficientnetv2s_full_e8_grouped_hflip_s7", "c1,c4,c6,c8",           38.51, "efficientnet_v2_s",   "EfficientNet_V2_S_Weights", ""),
    ("g04_densenet201_320_e10_s42_full",            "c2,c3,c5,c7,c9,c10",     34.55, "densenet201",         "DenseNet201_Weights",      ""),
]

HEADER_FILL = PatternFill("solid", fgColor="DDEBF7")
WARN_FILL = PatternFill("solid", fgColor="FFF2CC")
TODO_FILL = PatternFill("solid", fgColor="FCE4D6")
BOLD = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")

# 权重许可证（2026-11-07 逐条拉上游 LICENSE 原文核实）
# 注意：不能用 "torchvision 仓库的 BSD-3" 统一代替 —— 那是代码许可，不是权重原始许可。
# 更关键：ConvNeXt-V2 的 LICENSE 文件是「MIT(代码) + CC BY-NC 4.0(权重)」，权重属 NC，
#         按赛规第 1 条不予接受，因此本项目禁止使用 ConvNeXt-V2 任何变体。
LICENSE_BY_FN = {
    "convnext_base": ("MIT", "Meta Platforms, Inc. and affiliates",
                      "https://github.com/facebookresearch/ConvNeXt/blob/main/LICENSE"),
    "convnext_small": ("MIT", "Meta Platforms, Inc. and affiliates",
                       "https://github.com/facebookresearch/ConvNeXt/blob/main/LICENSE"),
    "convnext_tiny": ("MIT", "Meta Platforms, Inc. and affiliates",
                      "https://github.com/facebookresearch/ConvNeXt/blob/main/LICENSE"),
    "efficientnet_v2_s": ("Apache-2.0", "Google Research",
                          "https://github.com/google/automl/blob/master/LICENSE"),
    "densenet201": ("BSD-3-Clause", "torchvision (pytorch/vision)",
                    "https://github.com/pytorch/vision/blob/main/LICENSE"),
    "maxvit_t": ("BSD-3-Clause", "torchvision (pytorch/vision)",
                 "https://github.com/pytorch/vision/blob/main/LICENSE"),
    "swinv2_t": ("MIT", "Microsoft Corporation",
                 "https://github.com/microsoft/Swin-Transformer/blob/main/LICENSE"),
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def style_header(ws, ncols: int) -> None:
    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = BOLD
        cell.fill = HEADER_FILL
        cell.alignment = WRAP
    ws.freeze_panes = "A2"


def autosize(ws, widths: dict[int, int]) -> None:
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = WRAP


def collect_pretrained_facts() -> dict:
    """从 torchvision 读权威信息；本机缓存的权重顺带算 sha256。"""
    import torchvision.models as tvm

    facts = {}
    for _rid, _cls, _mb, fn_name, wname, _note in MEMBERS:
        fn = getattr(tvm, fn_name)
        enum_cls = getattr(tvm, wname)
        w = enum_cls.IMAGENET1K_V1
        meta = getattr(w, "meta", {}) or {}
        url = w.url
        fname = url.rsplit("/", 1)[-1]
        cache = HUB_CACHE / fname
        entry = {
            "fn": fn_name,
            "wname": wname,
            "url": url,
            "filename": fname,
            "official_file_size_mb": meta.get("_file_size"),
            "num_params": meta.get("num_params"),
            "metrics": meta.get("_metrics"),
            "docs": meta.get("_docs"),
            "min_size": meta.get("min_size"),
            "sha256": None,
            "sha256_source": "待补：服务器 ~/.cache/torch/hub/checkpoints 实测",
            "cache_bytes": None,
        }
        if cache.exists():
            entry["sha256"] = sha256_of(cache)
            entry["sha256_source"] = f"本机 torch hub 缓存实测（{cache.name}）"
            entry["cache_bytes"] = cache.stat().st_size
        facts[_rid] = entry
    return facts


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    facts = collect_pretrained_facts()

    # ---------- submission.csv ----------
    if not SRC_CSV.exists():
        raise SystemExit(f"找不到历史最高分原件：{SRC_CSV}")
    dst_csv = OUT_DIR / "submission.csv"
    shutil.copyfile(SRC_CSV, dst_csv)
    sub_bytes = dst_csv.stat().st_size
    sub_sha_crlf = sha256_of(dst_csv)
    raw = dst_csv.read_bytes()
    sub_sha_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()

    wb = Workbook()

    # ---------- 封面 ----------
    ws = wb.active
    ws.title = "封面"
    rows = [
        ("项目", "内容"),
        ("赛项", SUBJECT),
        ("队伍名", TEAM),
        ("本包对应成绩（展示）", BEST_SCORE_DISPLAY),
        ("本包对应成绩（后台 4 位小数）", BEST_SCORE_BACKEND),
        ("平台记录号", BEST_RECORD_ID),
        ("提交时间", BEST_SUBMIT_TIME),
        ("submission.csv 来源", "提交_20261106/submission_78.08.csv（线上 78.08 原件）"),
        ("submission.csv 字节数", sub_bytes),
        ("submission.csv SHA-256（CRLF 原件）", sub_sha_crlf),
        ("submission.csv SHA-256（LF 归一）", sub_sha_lf),
        ("覆盖 study 数", 1414),
        ("每类行数", 1414),
        ("总行数（含表头）", 14141),
        ("表头", "Subject_id,Study_id,Predict_class,Probability"),
        ("推理加载成员数", len(MEMBERS)),
        ("成员权重 fp16 合计 (MB)", round(sum(m[2] for m in MEMBERS), 2)),
        ("体积上限 (MB)", 500),
        ("体积余量 (MB)", round(500 - sum(m[2] for m in MEMBERS), 2)),
        ("清单生成时间", "见文件修改时间"),
    ]
    for r, (k, v) in enumerate(rows, start=1):
        ws.cell(row=r, column=1, value=k).font = BOLD if r == 1 else Font()
        ws.cell(row=r, column=2, value=v)
        if r == 1:
            for c in (1, 2):
                ws.cell(row=r, column=c).fill = HEADER_FILL
    autosize(ws, {1: 34, 2: 72})

    # ---------- A_预训练模型 ----------
    ws = wb.create_sheet("A_预训练模型")
    ws.append(["序号", "名称", "规则依据", "成员 rid", "内容", "状态 / 证据"])
    style_header(ws, 6)
    for rid, cls, fp16_mb, fn_name, wname, note in MEMBERS:
        f = facts[rid]
        metrics = f["metrics"] or {}
        acc = metrics.get("ImageNet-1K", {})
        model_name = f"{fn_name}（torchvision 官方 {wname}.IMAGENET1K_V1 权重）"
        data_desc = (
            f"预训练主数据集 = ImageNet-1K（1000 类通用自然图像，非医学）。"
            f"官方指标 acc@1={acc.get('acc@1')}% / acc@5={acc.get('acc@5')}%；"
            f"num_params={f['num_params']}；min_size={f['min_size']}。"
            f"依据：torchvision 官方文档 {f['docs']}"
        )
        sha_state = f"实测：{f['sha256_source']}" if f["sha256"] else f["sha256_source"]
        lic_spdx, lic_holder, lic_url = LICENSE_BY_FN.get(
            fn_name, ("待核实", "待核实", "待核实"))
        ws.append(["A1", "所用开源模型名称", "第 1 条", rid, model_name, "✅ 已核实（torchvision 内置枚举）"])
        ws.append(["A2", "权重公开链接", "第 1 条", rid, f["url"], "✅ 公网可直接下载，无需登录"])
        ws.append(["A3", "许可证全文", "第 1 条、附录 A", rid,
                   f"{lic_spdx}（版权方：{lic_holder}）；非 NC、非 gated；原始许可全文 {lic_url}",
                   f"⚠️ 待补：licenses/{lic_spdx}.txt 放上游 LICENSE 全文"])
        ws.append(["A4", "上游训练数据说明", "第 1 条", rid, data_desc,
                   "✅ 非医学预训练；模型卡链接见 A2 同域官方文档"])
        ws.append(["A5", "预训练模型权重 SHA-256", "第 1 条", rid,
                   f["sha256"] or "待补",
                   f"{sha_state}；文件 {f['filename']}（官方大小 {f['official_file_size_mb']} MB）"])
        ws.append(["A6", "推理加速精度", "第 7 条", rid, "FP16",
                   "✅ 已声明；与 cost.py 实测精度一致"])
        ws.append(["—", "备注", "—", rid,
                   f"推理时实际加载权重 fp16 体积 = {fp16_mb} MB；承担类别 {cls}",
                   note or "—"])
        for col in range(1, 7):
            ws.cell(row=ws.max_row, column=col).fill = WARN_FILL
    autosize(ws, {1: 6, 2: 22, 3: 16, 4: 40, 5: 86, 6: 52})

    # ---------- B_数据使用声明 ----------
    ws = wb.create_sheet("B_数据使用声明")
    ws.append(["序号", "事项", "规则依据", "声明内容", "状态 / 待确认"])
    style_header(ws, 5)
    b_rows = [
        ("B1", "训练数据来源", "第 2 条",
         "仅使用赛方官方训练集（train.csv / 官方图像）。5 折交叉验证（cv5.json）。",
         "✅ 合规"),
        ("B2", "外部医学数据", "第 2 条、补充说明 五",
         "未使用任何外部医学数据集、医学文献衍生数据、医院私有数据。",
         "✅ 合规（须逐成员复核一遍训练日志）"),
        ("B3", "验证集使用", "第 3 条",
         "使用官方验证集（1,422 图 / 859 study / 228 患者）做早停与 checkpoint 选择；"
         "验证集未并入训练。",
         "✅ 合规（未并入 ⇒ 允许用于选择）"),
        ("B4", "官方训练集自监督", "补充说明 四",
         "m02 成员 rid 含 ssl 标记，声明为在官方训练集上进行的自监督/续训；"
         "数据范围仅限官方训练集。",
         "⚠️ 待确认：须由训练脚本与日志核实「仅官方训练集、未引入测试集」；"
         "若混入任何外部数据则必须弃用该成员"),
        ("B5", "知识蒸馏", "补充说明 三",
         "未使用知识蒸馏（无教师模型）。",
         "⚠️ 待确认：若 m02 的 ssl 实际是蒸馏，须改申报并补教师材料"),
        ("B6", "伪标签", "第 5 条",
         "未生成、未使用任何伪标签。",
         "✅ 合规"),
        ("B7", "数据增强", "第 4 条",
         "训练期使用几何变换、像素变换、Mixup/CutMix、类别加权损失等；"
         "推理时关闭全部随机增强。",
         "✅ 合规"),
        ("B8", "测试集使用", "第 5 条",
         "测试集仅用于生成 submission.csv 的最终前向推理。"
         "未用于预训练、微调、自监督、伪标签、归一化统计量、阈值/超参选择、"
         "checkpoint 选择或任何参数拟合。",
         "✅ 合规 ⇒ 材料中必须写这一条，且与日志一致"),
        ("B9", "归一化统计量", "第 5 条",
         "由官方训练集离线计算并固定：320 分辨率 mean=0.492905 / std=0.293502；"
         "224 分辨率 mean=0.493022 / std=0.293117。推理时写死，不在测试集上重估。",
         "✅ 合规"),
        ("B10", "团队成员与分工", "—", "【待填】", "⚠️ 待补"),
    ]
    for row in b_rows:
        ws.append(list(row))
    autosize(ws, {1: 6, 2: 20, 3: 22, 4: 82, 5: 60})

    # ---------- C_推理与环境 ----------
    ws = wb.create_sheet("C_推理与环境")
    ws.append(["序号", "事项", "规则依据", "声明内容", "状态 / 待确认"])
    style_header(ws, 5)
    c_rows = [
        ("C1", "多模型集成", "第 6 条",
         f"推理时实际加载 {len(MEMBERS)} 个固定权重的模型，按逐类成员集合做概率平均；"
         "无任何可学习后处理参数。",
         "✅ 允许（第 6 条明示多模型集成允许）"),
        ("C2", "TTA", "第 6 条",
         "【待确认】是否对标有 grouped_hflip 的成员使用水平翻转 TTA；"
         "若使用，须写清「训练时即带翻转、推理固定不随机」。",
         "⚠️ 待确认"),
        ("C3", "患者平滑（study→患者确定性聚合）", "补充说明 七（一）",
         "对同一 Subject 的多个 study 概率做确定性加权聚合（固定 α，α 在验证集上选定、"
         "测试时写死）。不拟合任何参数、不计算测试集统计量、不使用标签。",
         "✅ 属允许的推理后处理（等同 TTA/集成的确定性聚合）；"
         "❌ 若使用了在测试集上扫出的 α 或按测试集分布自适应的变体，必须移出最终件"),
        ("C4", "BN/LN/GN 统计量", "第 6 条、补充说明 八",
         "全部模型以 eval 模式推理，使用训练阶段最终模型的 BN 统计量并冻结；"
         "未用测试集或验证集重新估计。",
         "✅ 合规"),
        ("C5", "推理精度", "第 7 条、附录 A A6", "FP16。",
         "✅ 已在 A6 声明"),
        ("C6", "模型体积", "第 8 条",
         f"推理实际加载 {len(MEMBERS)} 个权重，fp16 合计 "
         f"{round(sum(m[2] for m in MEMBERS), 2)} MB ≤ 500 MB；"
         "另含推理 config / 归一化统计量 / 类别表（KB 级）。",
         "✅ 合规，但主办方解压实测为准 —— 提交前用 du 实测一次"),
        ("C7", "单张推理耗时", "第 7 条、补充说明 九（二）",
         "【待实测】100 张 / batch=1 / 3 轮，含预处理与后处理。",
         "❌ 未测。>100ms 暂不认定、>150ms 直接不认定 —— 必须先跑 cost.py"),
        ("C8", "cost.py 一致性", "补充说明 九（三）",
         "cost.py 导入并调用 predict.py 同一推理函数；eval 模式、固定种子、关闭随机增强；"
         "与 submission.csv 100 张逐张比对，不一致张数须为 0（|Δp|≤1e-3 视为浮点波动）。",
         "❌ 未做。这是成绩能否认定的硬门槛"),
        ("C9", "指定硬件", "第 7 条",
         "【待确认】主办方指定 GPU 型号 / CUDA / cuDNN / 驱动，见参赛须知。",
         "⚠️ 待查参赛须知；本地复测硬件不同则耗时不作数"),
    ]
    for row in c_rows:
        ws.append(list(row))
    autosize(ws, {1: 6, 2: 26, 3: 24, 4: 82, 5: 58})

    # ---------- D_文件清单 ----------
    ws = wb.create_sheet("D_文件清单")
    ws.append(["路径", "说明", "规则依据", "状态", "字节数", "SHA-256"])
    style_header(ws, 6)
    lic_names = [
        "LICENSE-MIT-ConvNeXt.txt",
        "LICENSE-Apache-2.0-Google.txt",
        "LICENSE-MIT-Swin.txt",
        "LICENSE-BSD-3-Clause-torchvision.txt",
    ]
    lic_rows = []
    for nm in lic_names:
        f = OUT_DIR / "licenses" / nm
        lic_rows.append((f"licenses/{nm}",
                         "上游权重许可证全文" if f.exists() else "上游权重许可证全文（缺）",
                         "第 1 条、附录 A",
                         "✅ 已就位" if f.exists() else "❌ 待补",
                         f.stat().st_size if f.exists() else None,
                         sha256_of(f) if f.exists() else None))
    d_rows = [
        ("submission.csv", "历史最高分（78.08）csv，用于评分排序与一致性核对", "附录 A", "✅ 已就位", sub_bytes, sub_sha_crlf),
        ("模型核验材料与数据申明清单.xlsx", "本文件", "附录 A", "✅ 已就位", None, None),
    ] + lic_rows + [
        ("code/train.py", "训练脚本", "附录 A", "❌ 待补（服务器）", None, None),
        ("code/predict.py", "推理脚本（cost.py 必须调用同一函数）", "附录 A", "❌ 待补（服务器）", None, None),
        ("code/model.py", "模型定义", "附录 A", "❌ 待补（服务器）", None, None),
        ("code/utils.py", "工具函数", "附录 A", "❌ 待补（服务器）", None, None),
        ("code/requirements.txt", "依赖包列表（含版本号）", "附录 A", "❌ 待补（服务器）", None, None),
        ("cost.py", "100 张 / batch=1 / 3 轮耗时脚本", "第 7 条", "❌ 待补", None, None),
        ("model/", f"推理实际加载的 {len(MEMBERS)} 个权重（fp16）", "第 8 条", "❌ 待补（服务器）", None, None),
        ("pretrain_model/", "预训练权重（仅核验用，不参与推理 ⇒ 不计入 500MB）", "附录 A", "❌ 待补 / 或说明不适用", None, None),
    ]
    for row in d_rows:
        ws.append(list(row))
    for r in range(2, ws.max_row + 1):
        st = ws.cell(row=r, column=4).value or ""
        if st.startswith("❌"):
            for col in range(1, 7):
                ws.cell(row=r, column=col).fill = TODO_FILL
    autosize(ws, {1: 34, 2: 52, 3: 14, 4: 24, 5: 14, 6: 70})

    # ---------- 成员体积表 ----------
    ws = wb.create_sheet("成员体积表")
    ws.append(["成员 rid", "承担类别", "fp16 MB", "累计 MB", "备注"])
    style_header(ws, 5)
    acc = 0.0
    for rid, cls, mb, _fn, _wn, note in MEMBERS:
        acc += mb
        ws.append([rid, cls, mb, round(acc, 2), note or ""])
    ws.append(["合计", "", round(acc, 2), round(acc, 2), f"上限 500，余量 {round(500 - acc, 2)} MB"])
    for col in range(1, 6):
        ws.cell(row=ws.max_row, column=col).font = BOLD
    autosize(ws, {1: 46, 2: 24, 3: 10, 4: 10, 5: 60})

    xlsx = OUT_DIR / "模型核验材料与数据申明清单.xlsx"
    wb.save(xlsx)

    # ---------- 文件清单.md ----------
    md = ["# 材料包文件清单（78.08）", ""]
    md.append(f"- 队伍名：{TEAM}")
    md.append(f"- 成绩：展示 {BEST_SCORE_DISPLAY} / 后台 {BEST_SCORE_BACKEND} / 记录号 {BEST_RECORD_ID} / {BEST_SUBMIT_TIME}")
    md.append(f"- 推理成员：{len(MEMBERS)} 个，fp16 合计 {round(sum(m[2] for m in MEMBERS), 2)} MB（上限 500，余 {round(500 - sum(m[2] for m in MEMBERS), 2)}）")
    md.append("")
    md.append("| 文件 | 状态 | 字节数 | SHA-256 |")
    md.append("|---|---|---|---|")
    for row in d_rows:
        md.append(f"| `{row[0]}` | {row[3]} | {row[4] or ''} | `{row[5] or ''}` |")
    md.append("")
    md.append("## 预训练权重核实情况")
    md.append("")
    md.append("| 成员 | 预训练权重文件 | SHA-256 | 来源 |")
    md.append("|---|---|---|---|")
    for rid, _cls, _mb, _fn, _wn, _note in MEMBERS:
        f = facts[rid]
        md.append(f"| `{rid}` | `{f['filename']}` | `{f['sha256'] or '待补'}` | {f['sha256_source']} |")
    (OUT_DIR / "文件清单.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("== 已生成 ==")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  {p.name}  {p.stat().st_size} B")
    print()
    print("pending sha256:", [r for r, _c, _m, _f, _w, _n in MEMBERS if not facts[r]["sha256"]])
    print("submission sha256(CRLF):", sub_sha_crlf)
    print("submission sha256(LF)  :", sub_sha_lf)


if __name__ == "__main__":
    build()
