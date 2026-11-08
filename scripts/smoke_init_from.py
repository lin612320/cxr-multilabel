"""本地 CPU 冒烟：验证 init_from 护栏在**真实 train.py 主流程**里起作用。

两个 case：
  ok  ---- 权重只有骨干（无分类头，模拟 22k 转换器产物）→ 必须正常跑完
  bad ---- 键名全错（模拟拿错文件/转换失败）→ 必须在开跑前抛 RuntimeError 中止

用的是 configs/smoke_cpu.yaml 的截断数据量，CPU 上几分钟一轮，不产生有意义的结果。
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train import build_model  # noqa: E402

TMP = ROOT / "tmp" / "smoke_init"
BASE_CFG = (ROOT / "configs" / "smoke_cpu.yaml").read_text(encoding="utf-8")


def make_ckpt(tag: str, scramble: bool) -> Path:
    m = build_model("densenet121", 10, pretrained=False)
    sd = {k: v.clone() for k, v in m.state_dict().items()
          if not k.startswith("classifier.")}
    assert len(sd) > 100, f"骨干只有 {len(sd)} 个张量"
    if scramble:
        sd = {f"wrong_ns.{k}": v for k, v in sd.items()}
    p = TMP / f"densenet121_{tag}.pth"
    torch.save({"model": sd, "state_dict": sd, "model_name": "densenet121"}, p)
    return p


def write_cfg(tag: str, ckpt: Path) -> Path:
    txt = BASE_CFG
    txt = re.sub(r"^epochs:.*$", "epochs: 1", txt, flags=re.M)
    txt = re.sub(r"^max_train_images:.*$", "max_train_images: 96", txt, flags=re.M)
    txt = re.sub(r"^max_val_images:.*$", "max_val_images: 48", txt, flags=re.M)
    txt = txt.replace("pretrained: false", "pretrained: false", 1)
    txt += f"\ninit_from: {ckpt.as_posix()}\n"
    p = TMP / f"cfg_{tag}.yaml"
    p.write_text(txt, encoding="utf-8")
    return p


def run(tag: str, cfg: Path) -> tuple[int, str]:
    out = TMP / f"out_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "src" / "train.py"),
           "--config", str(cfg), "--out", str(out), "--run-id", f"smoke_{tag}",
           "--data-split", str(ROOT / "splits" / "cv5.json")]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=1800)
    log = (p.stdout or "") + (p.stderr or "")
    (TMP / f"log_{tag}.txt").write_text(log, encoding="utf-8")
    return p.returncode, log


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)

    ok_ckpt = make_ckpt("ok", scramble=False)
    bad_ckpt = make_ckpt("bad", scramble=True)

    rc, log = run("ok", write_cfg("ok", ok_ckpt))
    if rc != 0:
        print(f"[FAIL] ok case 退出码 {rc}，日志尾部：\n{log[-1500:]}")
        return 2
    if "missing(骨干) = 无" not in log:
        print(f"[FAIL] ok case 跑完但没打印「missing(骨干) = 无」，日志尾部：\n{log[-1500:]}")
        return 3
    if "权重封装键 = model" not in log:
        print("[FAIL] ok case 没走 model 解包分支，日志尾部：\n" + log[-1200:])
        return 4
    print("[OK] ok case：骨干全装、封装解包正常、跑完 1 轮")

    rc, log = run("bad", write_cfg("bad", bad_ckpt))
    if rc == 0:
        print("[FAIL] bad case 居然跑完了 —— 护栏没生效（静默从零训练）")
        return 5
    if "未加载" not in log:
        print(f"[FAIL] bad case 有非零退出但不是护栏报的，日志尾部：\n{log[-1500:]}")
        return 6
    if "Traceback" not in log:
        print("[FAIL] bad case 没有 traceback，异常可能被吞了")
        return 7
    print("[OK] bad case：开跑前就被护栏拦下（RuntimeError + traceback）")

    print("\n[ALL OK] init_from 护栏在真实 train.py 主流程里生效。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
