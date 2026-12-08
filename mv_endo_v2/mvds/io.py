"""On-disk formats.

- ``.nds``: several arrays in one file, each zlib-compressed (level 1) with a one-line text header.  Float buffers are
  stored as float16 (relative precision 5e-4, i.e. ~70 dB), geometry as int16 / float32 / uint8.  Array layout is
  (channels, height, width), torch style.
- images: 8-bit PNG, (height, width, channels).
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

MAGIC = b"MVDS2"


def dumps(arrays: dict, level: int = 1) -> bytes:
    parts, head = [], [MAGIC + b" " + str(len(arrays)).encode() + b"\n"]
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        blob = zlib.compress(arr.tobytes(), level)
        head.append(f"{name} {arr.dtype.str} {','.join(map(str, arr.shape))} {len(blob)}\n".encode())
        parts.append(blob)
    return b"".join(head) + b"\n" + b"".join(parts)


def loads(raw: bytes) -> dict:
    head, payload = raw.split(b"\n\n", 1)
    lines = head.decode().split("\n")
    out, offset = {}, 0
    for line in lines[1:]:
        name, dtype, shape, size = line.split(" ")
        size = int(size)
        arr = np.frombuffer(zlib.decompress(payload[offset : offset + size]), dtype=np.dtype(dtype))
        out[name] = arr.reshape([int(s) for s in shape.split(",")])
        offset += size
    return out


def save(path, arrays: dict, level: int = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(arrays, level))


def load(path) -> dict:
    return loads(Path(path).read_bytes())


def save_png(path, img) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(img)).save(path, compress_level=3)


def load_png(path):
    return np.asarray(Image.open(path))


def save_json(path, obj) -> None:
    def conv(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=conv))


def load_json(path):
    return json.loads(Path(path).read_text())
