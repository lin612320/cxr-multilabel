"""cxr_zip.py - read entries out of a zip whose central directory is missing/partial.

The contest archive is still downloading, and zip stores the central directory at the
END of the file, so `zipfile.ZipFile` refuses to open it. But every entry's *local file
header* sits inline, in write order, right in front of its data. Walking those headers
gives a complete inventory of everything that has landed so far.

Usage:
    from cxr_zip import PartialZip
    pz = PartialZip(r"D:\\cxr_first-....zip.qkdownloading")
    entries = pz.index()                 # list[Entry]
    data = pz.read(entries[4])           # bytes
    pz.extract(entries[4], Path("out.jpg"))
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

LOCAL_SIG = 0x04034B50
_CENTRAL_SIG = 0x02014B50
_HDR = struct.Struct("<IHHHHHIIIHH")  # sig, ver, flags, method, time, date, crc, csize, usize, nlen, elen

METHOD_STORED = 0
METHOD_DEFLATE = 8


@dataclass(frozen=True)
class Entry:
    offset: int
    name: str
    method: int
    flags: int
    csize: int
    usize: int
    data_start: int

    @property
    def is_dir(self) -> bool:
        return self.name.endswith("/")

    @property
    def next_pos(self) -> int:
        return self.data_start + self.csize


class PartialZip:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

    @property
    def size(self) -> int:
        return self.path.stat().st_size

    def index(self, max_entries: int | None = None) -> list[Entry]:
        """Walk local file headers sequentially from offset 0."""
        entries: list[Entry] = []
        total = self.size
        with open(self.path, "rb") as fh:
            pos = 0
            while pos + _HDR.size <= total:
                fh.seek(pos)
                head = fh.read(_HDR.size)
                if len(head) < _HDR.size:
                    break
                (sig, _ver, flags, method, _t, _d, _crc,
                 csize, usize, nlen, elen) = _HDR.unpack(head)
                if sig != LOCAL_SIG:
                    break  # hit the download frontier, or the central directory
                name = fh.read(nlen).decode("utf-8", "replace")
                data_start = pos + _HDR.size + nlen + elen
                entries.append(Entry(pos, name, method, flags, csize, usize, data_start))
                if max_entries is not None and len(entries) >= max_entries:
                    break
                pos = data_start + csize
        return entries

    def iter_index(self, max_entries: int | None = None) -> Iterator[Entry]:
        yield from self.index(max_entries)

    def _locate(self, entry: Entry) -> int:
        """Return the true data offset. The csv index omits the extra-field length,
        so re-read it from the header rather than trusting a stale value."""
        with open(self.path, "rb") as fh:
            fh.seek(entry.offset)
            head = fh.read(_HDR.size)
            nlen = struct.unpack_from("<H", head, 26)[0]
            elen = struct.unpack_from("<H", head, 28)[0]
        return entry.offset + _HDR.size + nlen + elen

    def read(self, entry: Entry) -> bytes:
        if entry.is_dir or entry.csize == 0:
            return b""
        start = self._locate(entry)
        if start + entry.csize > self.size:
            raise EOFError(
                f"{entry.name}: declared {entry.csize} B at {start}, "
                f"file only has {self.size - start} B (download still in flight)"
            )
        with open(self.path, "rb") as fh:
            fh.seek(start)
            raw = fh.read(entry.csize)
        if entry.method == METHOD_STORED:
            return raw
        if entry.method == METHOD_DEFLATE:
            return zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)
        raise NotImplementedError(f"compression method {entry.method} ({entry.name})")

    def extract(self, entry: Entry, dest: str | Path) -> Path:
        dest = Path(dest)
        if entry.is_dir:
            dest.mkdir(parents=True, exist_ok=True)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.read(entry))
        return dest


def build_index_csv(pz: PartialZip, out_csv: str | Path) -> int:
    """Dump the inventory to csv so later stages do not re-walk the archive."""
    import csv

    entries = pz.index()
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Offset", "Name", "Method", "Flags", "Csize", "Usize"])
        for e in entries:
            w.writerow([e.offset, e.name, e.method, e.flags, e.csize, e.usize])
    return len(entries)


if __name__ == "__main__":
    import sys

    pz = PartialZip(sys.argv[1])
    ents = pz.index()
    print(f"entries={len(ents)}  file={pz.size / 2**30:.3f} GB")
    for e in ents[:10]:
        print(f"  {e.offset:>12}  m={e.method}  {e.csize:>9}  {e.name}")
