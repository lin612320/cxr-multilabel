#!/usr/bin/env python3
"""extract_archive.py — 解压比赛数据归档。

50 GB / 6.6 万条目的规模，单线程太慢，所以按条目分块、每线程各持一个
ZipFile 句柄并行解压（Python 的 ZipFile 对象本身不是线程安全的，不能共享）。

特性：
  - 可续跑：目标文件已存在且大小一致就跳过，中断后重跑不会重复解压
  - 有进度：每 N 个文件输出一行，便于后台作业观察
  - 解压后校验：按 split 统计图片数，与归档清单逐一比对

用法：
    python scripts/extract_archive.py --zip D:\\cxr_first.zip --out D:\\cxr_data
    python scripts/extract_archive.py --zip ... --out ... --verify-only
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def plan(zip_path: Path) -> tuple[list[tuple[str, int]], dict[str, int]]:
    """返回 (待解压条目列表, 各 split 图片数) 和统计。"""
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
    entries = [(i.filename, i.file_size) for i in infos]
    counts: Counter[str] = Counter()
    for name, _ in entries:
        if name.lower().endswith(".jpg"):
            parts = name.split("/")
            if len(parts) > 2 and parts[1] in ("train", "valid", "test"):
                counts[parts[1]] += 1
    return entries, dict(counts)


def worker(zip_path: Path, out_dir: Path, chunk: list[tuple[str, int]],
           stats: dict, lock: threading.Lock, idx: int, total: int) -> None:
    done = skipped = failed = 0
    with zipfile.ZipFile(zip_path) as zf:
        for name, size in chunk:
            dest = out_dir / name
            try:
                if dest.exists() and dest.stat().st_size == size:
                    skipped += 1
                    continue
                if name.endswith("/"):
                    dest.mkdir(parents=True, exist_ok=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".part")
                with zf.open(name) as src, open(tmp, "wb") as dst:
                    while True:
                        blk = src.read(1 << 20)
                        if not blk:
                            break
                        dst.write(blk)
                tmp.replace(dest)
                done += 1
            except Exception as exc:
                failed += 1
                log(f"  [WARN] {name}: {type(exc).__name__}: {exc}")
    with lock:
        stats["extracted"] += done
        stats["skipped"] += skipped
        stats["failed"] += failed


def extract(zip_path: Path, out_dir: Path, workers: int, chunk_size: int) -> int:
    entries, expect = plan(zip_path)
    log(f"归档条目 {len(entries):,}；期望图片数 {expect}")
    log(f"输出目录 {out_dir}")
    log(f"线程 {workers}，分块 {chunk_size}")
    log("-" * 72)

    files = [(n, s) for n, s in entries if not n.endswith("/")]
    chunks = [files[i:i + chunk_size] for i in range(0, len(files), chunk_size)]
    log(f"共 {len(files):,} 个文件，切 {len(chunks)} 块")

    stats = {"extracted": 0, "skipped": 0, "failed": 0}
    lock = threading.Lock()
    t0 = time.time()

    def run_chunk(i: int, ch: list[tuple[str, int]]) -> None:
        worker(zip_path, out_dir, ch, stats, lock, i, len(chunks))

    threads: list[threading.Thread] = []
    pending = list(enumerate(chunks))
    idx = 0
    # 控制并发：始终维持 workers 个线程
    while idx < len(pending) or threads:
        while len(threads) < workers and idx < len(pending):
            i, ch = pending[idx]
            t = threading.Thread(target=run_chunk, args=(i, ch), daemon=True)
            t.start()
            threads.append(t)
            idx += 1
        threads = [t for t in threads if t.is_alive()]
        elapsed = time.time() - t0
        done = stats["extracted"] + stats["skipped"]
        rate = done / elapsed if elapsed > 0 else 0
        log(f"  {done:,}/{len(files):,}  "
            f"新解 {stats['extracted']:,}  跳过 {stats['skipped']:,}  失败 {stats['failed']}  "
            f"{rate:.0f} 文件/s  {elapsed:.0f}s")
        time.sleep(3)

    log("-" * 72)
    log(f"解压完成：新解 {stats['extracted']:,}  跳过 {stats['skipped']:,}  失败 {stats['failed']}")
    log(f"耗时 {(time.time() - t0) / 60:.1f} 分钟")
    return 0 if stats["failed"] == 0 else 1


def verify(out_dir: Path, expect: dict[str, int]) -> int:
    log("=" * 72)
    log("解压后校验")
    log("=" * 72)
    ok = True
    data_root = out_dir / "cxr_first"
    for split, want in sorted(expect.items()):
        d = data_root / split
        if not d.exists():
            log(f"[FAIL] {split:<6} 目录不存在: {d}")
            ok = False
            continue
        got = sum(1 for _ in d.rglob("*.jpg"))
        same = got == want
        ok = ok and same
        log(f"[{' OK ' if same else 'FAIL'}] {split:<6} 图片 {got:,} / 期望 {want:,}")
    for csv in ("train.csv", "valid.csv", "test.csv"):
        p = data_root / csv
        if p.exists():
            log(f"[ OK ] {csv:<10} {p.stat().st_size:,} 字节")
        else:
            log(f"[FAIL] {csv:<10} 缺失")
            ok = False
    log("-" * 72)
    log("EXTRACT VERIFIED" if ok else "EXTRACT VERIFY FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="解压比赛数据归档（并行、可续跑）")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    out_dir = Path(args.out)
    if not zip_path.exists():
        log(f"[FAIL] 归档不存在: {zip_path}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    _, expect = plan(zip_path)

    if not args.verify_only:
        rc = extract(zip_path, out_dir, args.workers, args.chunk_size)
        if rc != 0:
            log("解压过程中有文件失败，先看上面的 WARN")

    return verify(out_dir, expect)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] extract_archive.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
