"""common.py — L2 运维脚本的共用工具。

所有 ops/scripts 下的脚本都通过这里读写 state.json、计算 md5、输出结构化结果。

设计约束：
  1. 只依赖 Python 标准库。L2 的环境不可控，多一个依赖就多一个失败点。
  2. 所有状态变更立即落盘。agent 会话中断后，新会话读 state.json 就能续上。
  3. 退出码语义固定，agent 只需判断退出码，不需要理解输出内容。
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CST = timezone(timedelta(hours=8))

# ---- 退出码（agent 只认这个） ----
EXIT_OK = 0             # 通过
EXIT_CHECK_FAILED = 1   # 校验不通过 —— 合法结果，agent 应产出 BLOCKED.md 并停止
EXIT_USAGE = 2          # 用法错误
EXIT_INTERNAL = 3       # 脚本自身异常 —— 必须停下提问，不许自己修

# ---- 状态取值 ----
ST_PENDING = "pending"
ST_RUNNING = "running"
ST_DONE = "done"
ST_FAILED = "failed"
ST_SUSPICIOUS = "suspicious"
TERMINAL = {ST_DONE, ST_FAILED, ST_SUSPICIOUS}

# ---- metrics.json 必需字段 ----
REQUIRED_METRIC_FIELDS = (
    "run_id", "git_commit", "config_md5", "data_split_md5",
    "macro_auc", "macro_f1", "per_class_auc", "epochs", "minutes",
)


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def log(msg: str) -> None:
    """打印一行。对控制台编码做兜底 —— Windows 默认 GBK 控制台遇到非 GBK 字符
    （全角标点、BOM、emoji）会抛 UnicodeEncodeError 把脚本整个打崩。
    这类崩溃看起来像「工具坏了」，实际只是显示层问题，必须区分开。"""
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def flush_stdout_utf8() -> None:
    """Windows 控制台默认 codepage 会吃掉中文；能改就改，改不了就算了。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass


def md5_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(chunk)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    tmp.replace(path)          # 原子替换，避免半截文件


def version_tuple(s: str) -> tuple[int, ...]:
    """'2.10.0+cu128' -> (2, 10, 0)；无法解析的部分忽略。"""
    out: list[int] = []
    for part in str(s).split("."):
        num = ""
        for ch in part:
            if ch.isdigit():
                num += ch
            else:
                break
        if num == "":
            break
        out.append(int(num))
    return tuple(out)


def cmp_version(actual: str, op: str, expected: str) -> bool:
    if op == "~":                      # 包含
        return str(expected).lower() in str(actual).lower()
    a, e = version_tuple(actual), version_tuple(expected)
    n = max(len(a), len(e))
    a = a + (0,) * (n - len(a))
    e = e + (0,) * (n - len(e))
    if op == "=":
        return a == e
    if op == ">=":
        return a >= e
    if op == "<=":
        return a <= e
    raise ValueError(f"不支持的比较符: {op}")


# --------------------------------------------------------------------------
# env.lock
# --------------------------------------------------------------------------

def parse_env_lock(path: str | Path) -> list[tuple[str, str, str]]:
    """返回 [(key, op, value)]。格式: key op value，'#' 起注释，空行忽略。"""
    rules: list[tuple[str, str, str]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"env.lock 格式错误: {raw!r}（应为 'key op value'）")
        key, op, val = parts
        if op not in ("=", ">=", "<=", "~"):
            raise ValueError(f"env.lock 不支持的比较符: {op!r}")
        rules.append((key, op, val))
    return rules


# --------------------------------------------------------------------------
# 批次目录 / manifest / state
# --------------------------------------------------------------------------

def manifest_path(batch_dir: str | Path) -> Path:
    return Path(batch_dir) / "batch_manifest.json"


def state_path(batch_dir: str | Path) -> Path:
    return Path(batch_dir) / "state.json"


def load_manifest(batch_dir: str | Path) -> dict:
    p = manifest_path(batch_dir)
    if not p.exists():
        raise FileNotFoundError(f"找不到批次清单: {p}")
    m = read_json(p)
    for key in ("batch_id", "git_commit", "data_split", "configs"):
        if key not in m:
            raise ValueError(f"batch_manifest.json 缺少必需字段: {key}")
    return m


def build_state(manifest: dict) -> dict:
    return {
        "batch_id": manifest["batch_id"],
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "gate": {"status": ST_PENDING, "checked_at": None, "failures": [], "config_md5": {}},
        "runs": {
            cfg: {
                "status": ST_PENDING,
                "attempts": 0,
                "started_at": None,
                "ended_at": None,
                "exit_code": None,
                "reason": None,
            }
            for cfg in manifest["configs"]
        },
    }


def load_state(batch_dir: str | Path) -> dict:
    p = state_path(batch_dir)
    if not p.exists():
        raise FileNotFoundError(f"找不到 state.json: {p}（门卫还没跑过？）")
    return read_json(p)


def save_state(batch_dir: str | Path, state: dict) -> None:
    state["updated_at"] = now_iso()
    write_json(state_path(batch_dir), state)


def repo_root() -> Path:
    """ops/scripts/common.py -> 仓库根目录"""
    return Path(__file__).resolve().parents[2]


def results_dir(batch_id: str, run_id: str | None = None) -> Path:
    base = repo_root() / "results" / batch_id
    return base / run_id if run_id else base


# --------------------------------------------------------------------------
# 校验结果的收集与输出
# --------------------------------------------------------------------------

class Checks:
    """把一串校验结果收集起来，最后统一输出。"""

    def __init__(self) -> None:
        self.items: list[tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> bool:
        self.items.append((name, bool(ok), detail))
        return ok

    @property
    def passed(self) -> bool:
        return all(ok for _, ok, _ in self.items)

    @property
    def failures(self) -> list[str]:
        return [f"{n}: {d}" if d else n for n, ok, d in self.items if not ok]

    def render(self) -> str:
        lines = []
        for name, ok, detail in self.items:
            mark = "[ OK ]" if ok else "[FAIL]"
            lines.append(f"{mark} {name}" + (f"  -- {detail}" if detail else ""))
        return "\n".join(lines)
