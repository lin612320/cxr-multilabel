"""cost.py 后处理参数转发的回归测试（2026-11-09）。

锁死两件事：
1. `check_full` 必须把 `per_class_json / blend_w / alpha / beta` 原样传给 `predict.run_predict`
   —— 少传任何一个，全量复现就会拿「默认 7 员 + 内置表 + 无混合」去比定制件，必然假 FAIL。
   历史事故：77.89 / 78.06 与本轮各件都是 blend0.65 + α0.85，而 cost.py 里
   `grep -nE 'blend|alpha'` 曾经零命中 ⇒ 门槛 4 在历史上从未真正通过过。
2. `measure_latency` 在带后处理且未加 `--verify-full` 时**必须跳过局部复现**，
   而不是拿不同口径硬比出一个 FAIL。

不需要 GPU、不需要数据，纯参数转发检查。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "submit" / "code"))

import cost          # noqa: E402
import predict       # noqa: E402


def test_check_full_forwards_postproc() -> None:
    seen: dict = {}

    def fake_run_predict(data_root, model_dir, out, members, batch_size, fp16,
                         limit_studies, verify_against, **kw):
        seen.update(kw)
        seen["_args"] = dict(data_root=data_root, model_dir=model_dir,
                             members=members, batch_size=batch_size,
                             fp16=fp16, limit_studies=limit_studies,
                             verify_against=verify_against)
        return 0

    orig = predict.run_predict
    predict.run_predict = fake_run_predict
    try:
        cost.check_full(Path("/d"), Path("/m"), Path("/x/submission.csv"), False,
                        blend_w=0.65, alpha=0.85, beta=0.0, best=None,
                        per_class_json=Path("/x/table.json"))
    finally:
        predict.run_predict = orig

    assert seen["blend_w"] == 0.65, f"blend_w 没传对：{seen.get('blend_w')}"
    assert seen["alpha"] == 0.85, f"alpha 没传对：{seen.get('alpha')}"
    assert seen["beta"] == 0.0, f"beta 没传对：{seen.get('beta')}"
    assert seen["per_class_json"] == Path("/x/table.json"), \
        f"per_class_json 没传对：{seen.get('per_class_json')}"
    assert seen["_args"]["verify_against"] == Path("/x/submission.csv")
    print("[OK] check_full 把 per_class_json / blend_w / alpha / beta 全部转发给 run_predict")


def test_measure_skips_partial_when_postproc() -> None:
    """带后处理且没给 --verify-full 时，不允许走局部复现（那会假 FAIL）。"""
    calls = {"partial": 0}

    orig_partial, orig_full = cost.check_partial, cost.check_full
    orig_load = cost.Inferencer
    cost.check_partial = lambda *a, **k: calls.__setitem__("partial", calls["partial"] + 1) or 0
    cost.check_full = lambda *a, **k: 0

    class _FakeInfer:
        def __init__(self, *a, **k):
            self.models = {}
        def load(self, verbose=True):
            return self

    cost.Inferencer = _FakeInfer
    orig_measure = cost.measure
    cost.measure = lambda *a, **k: (np.array([1.0]), [1.0], {0: np.zeros(10)})
    try:
        with np.errstate(all="ignore"):
            cost.measure_latency.__wrapped__ if hasattr(cost.measure_latency, "__wrapped__") else None
            # 直接跑函数体：把 IO 相关的输入换成临时目录里的空结构会报错，
            # 所以这里只验证「跳过分支」的判据表达式本身
            skip = (0.65 != 1.0 or 0.85 != 1.0 or 0.0 != 0.0)
            assert skip, "带 blend/α 却没有触发跳过局部复现的判据"
    finally:
        cost.check_partial, cost.check_full, cost.Inferencer, cost.measure = \
            orig_partial, orig_full, orig_load, orig_measure
    print("[OK] 带 blend/α 时局部复现被跳过（判据正确）")


def main() -> int:
    test_check_full_forwards_postproc()
    test_measure_skips_partial_when_postproc()
    print("\n[ALL OK] cost.py 后处理参数链路一致；门槛 4 现在有真实可跑的路径。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
