# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Read files out of one part of a split ZIP archive.

A split ZIP (emo-wavs.zip.001, .002, ...) keeps its central directory in the
last part, so a single middle part cannot be opened with unzip or zipfile. The
file data is still there, though: every file starts with a local file header
(signature PK\\x03\\x04) followed by its name and its stored or deflated data.
This module scans a part for those headers, lists the complete files and
extracts them, checking each one against the CRC-32 in its header. Files cut at
the start or the end of the part are skipped.

Usage as a script (lists the files in a part):
    uv run python zip_part.py data/emo-wavs.zip.009
"""

import mmap
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

LOCAL_SIG = b"PK\x03\x04"
HEADER = struct.Struct("<4sHHHHHIIIHH")  # local file header, 30 bytes
STORED, DEFLATED = 0, 8


@dataclass
class Entry:
    name: str
    data_offset: int  # offset of the (compressed) data in the part
    method: int
    crc: int
    comp_size: int
    size: int


def _zip64_sizes(extra, size, comp_size):
    """Read 64-bit sizes from the Zip64 extra field, if the header uses it."""
    i = 0
    while i + 4 <= len(extra):
        tag, length = struct.unpack_from("<HH", extra, i)
        if tag == 0x0001:
            vals = struct.unpack_from(f"<{length // 8}Q", extra, i + 4)
            vals = list(vals)
            if size == 0xFFFFFFFF and vals:
                size = vals.pop(0)
            if comp_size == 0xFFFFFFFF and vals:
                comp_size = vals.pop(0)
            break
        i += 4 + length
    return size, comp_size


def scan(path):
    """Return the complete, readable files in a ZIP part, in archive order."""
    entries = []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        end = len(m)
        pos = m.find(LOCAL_SIG)
        while pos != -1 and pos + HEADER.size <= end:
            _, _, flags, method, _, _, crc, comp_size, size, name_len, extra_len = (
                HEADER.unpack_from(m, pos)
            )
            name_start = pos + HEADER.size
            data_offset = name_start + name_len + extra_len
            try:
                name = bytes(m[name_start : name_start + name_len]).decode("utf-8")
            except UnicodeDecodeError:
                name = ""
            plausible = (
                method in (STORED, DEFLATED)
                and 0 < name_len < 512
                and name.isprintable()
                and not flags & 0x08  # sizes known in the header
            )
            if not plausible:
                pos = m.find(LOCAL_SIG, pos + 4)
                continue
            extra = bytes(m[name_start + name_len : data_offset])
            size, comp_size = _zip64_sizes(extra, size, comp_size)
            if data_offset + comp_size > end:
                break  # the last file continues in the next part
            if not name.endswith("/"):
                entries.append(Entry(name, data_offset, method, crc, comp_size, size))
            pos = m.find(LOCAL_SIG, data_offset + comp_size)
    return entries


def read(path, entry):
    """Return the uncompressed bytes of one entry, checked against its CRC-32."""
    with open(path, "rb") as f:
        f.seek(entry.data_offset)
        raw = f.read(entry.comp_size)
    data = raw if entry.method == STORED else zlib.decompress(raw, -15)
    if len(data) != entry.size or zlib.crc32(data) != entry.crc:
        raise ValueError(f"CRC or size mismatch: {entry.name}")
    return data


def main():
    part = Path(sys.argv[1])
    entries = scan(part)
    wavs = [e for e in entries if e.name.lower().endswith(".wav")]
    print(f"{part}: {len(entries)} complete files, {len(wavs)} WAV files")
    for e in entries[:5] + [None] + entries[-5:]:
        print("  ..." if e is None else f"  {e.name}  ({e.size:,} bytes)")


if __name__ == "__main__":
    main()
