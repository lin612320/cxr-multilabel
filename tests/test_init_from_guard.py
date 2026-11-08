"""init_from 权重加载的护栏测试（2026-11-25 静默降级事故的回归测试）。

背景：`load_state_dict(strict=False)` 在「键名完全不匹配」时是**静默成功**的——
返回一堆 missing、模型还是随机初始化，日志只留一行警告，然后白跑 6 小时。
本测试锁死三件事：

1. 分类头 / num_batches_tracked 缺席 → 放行（预期行为）；
2. 骨干参数缺席 → `apply_init_from` 抛 RuntimeError（硬失败，不能静默）；
3. 「model / state_dict / 裸 dict」三种封装都能被正确解包并真的加载进权重。

不需要网络、不需要真实 timm 权重：用 torchvision 自己造同构权重文件。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import (  # noqa: E402
    apply_init_from,
    build_model,
    init_missing_backbone_keys,
)


def _quiet(_msg: str) -> None:
    pass


def _headless_convnext_tiny(num_classes: int = 1000) -> dict:
    """造一份「转换器落盘格式」的权重：全部骨干参数，无分类头。"""
    import torchvision.models as tvm
    sd = tvm.convnext_tiny(weights=None, num_classes=num_classes).state_dict()
    return {k: v for k, v in sd.items() if not k.startswith("classifier.")}


def _run(sd_obj, model, tmp: Path, tag: str, expect_raise: bool) -> None:
    p = tmp / f"{tag}.pth"
    torch.save(sd_obj, p)
    prov: dict = {}
    try:
        apply_init_from(model, str(p), "convnext_tiny", prov, _quiet)
    except RuntimeError as e:
        if not expect_raise:
            raise AssertionError(f"[{tag}] 不该抛错，却抛了：{e}") from e
        assert "未加载" in str(e), f"[{tag}] 异常信息不像骨干缺口：{e}"
        print(f"[OK] {tag}: 已按预期硬失败——{str(e).splitlines()[0][:60]}…")
        return
    if expect_raise:
        raise AssertionError(f"[{tag}] 骨干参数有缺口却没抛错，静默降级了")
    assert prov.get("init_weights", {}).get("sha256"), f"[{tag}] 没记 sha256 台账"
    print(f"[OK] {tag}: 加载成功，sha256 台账已记")


def main() -> int:
    # ---- 1. 缺口的判定口径 ----
    tolerated = ["classifier.2.weight", "fc.weight", "head.weight",
                 "heads.head.bias", "proj.0.weight",
                 "features.0.1.num_batches_tracked"]
    assert init_missing_backbone_keys(tolerated) == [], "预期容忍的键被判成了缺口"
    assert init_missing_backbone_keys(["features.5.0.block.5.weight"]) == \
        ["features.5.0.block.5.weight"], "骨干参数缺口没被识别"
    print("[OK] 判定口径：分类头/buffer 容忍，骨干参数不容忍")

    sd = _headless_convnext_tiny()
    assert len(sd) > 150, f"造的权重只有 {len(sd)} 个张量，不像 convnext_tiny"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ---- 2. 三种封装 × 无缺口 → 都要真的加载进去 ----
        for tag, obj in (
            ("wrap_model", {"model": sd, "model_name": "convnext_tiny"}),
            ("wrap_state_dict", {"state_dict": sd}),
            ("bare_dict", sd),
        ):
            m = build_model("convnext_tiny", 10, pretrained=False)
            before = m.features[0][0].weight.detach().clone()
            _run(obj, m, tmp, tag, expect_raise=False)
            after = m.features[0][0].weight.detach()
            assert not torch.equal(before, after), f"[{tag}] 权重根本没被替换"
            assert torch.equal(after, sd["features.0.0.weight"]), \
                f"[{tag}] 加载进来的值和源文件不一致"

        # ---- 3. 骨干缺一个键 → 必须硬失败 ----
        holey = {k: v for k, v in sd.items()
                 if k != "features.5.0.block.5.weight"}
        assert len(holey) == len(sd) - 1
        m = build_model("convnext_tiny", 10, pretrained=False)
        _run(holey, m, tmp, "backbone_hole", expect_raise=True)

        # ---- 4. 键名完全不对（比如拿去喂 resnet）→ 也必须硬失败 ----
        wrong = {f"totally_wrong.{k}": v for k, v in sd.items()}
        m = build_model("convnext_tiny", 10, pretrained=False)
        _run(wrong, m, tmp, "wrong_namespace", expect_raise=True)

        # ---- 5. 体位条件头（ViewFusedModel）：骨干仍在、头缺席 → 放行 ----
        m = build_model("convnext_tiny", 10, pretrained=False, extra_dim=3)
        keys = set(m.state_dict())
        assert any(k.startswith("backbone.") for k in keys), "ViewFusedModel 键前缀不是 backbone."
        assert "head.weight" in keys, "ViewFusedModel 头不是 head."
        # 造一份同构的「含 backbone + 头的完整权重」再抠掉头，模拟换头场景
        full = {k.replace("backbone.", "", 1): v for k, v in m.state_dict().items()
                if k.startswith("backbone.")}
        _run(full, m, tmp, "view_fused_no_head", expect_raise=False)

    print("\n[ALL OK] init_from 护栏：静默降级已被堵死，三种封装都能真加载。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
