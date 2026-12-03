"""Lossless image encodings for moving canonical cards between nodes.

Every encoding here must return the exact pixels that were sent: the served
system has to reproduce benchmark outputs (contract 22.6), and even one changed
pixel can change a generated character. JPEG is therefore not offered.

The encodings trade bytes on the wire against CPU time at both ends:

    raw        no compression: the most bytes, almost no CPU
    zlib       generic byte compression of the raw array
    png        image-aware filtering + deflate (level 1 fast ... 9 small)
    webp       lossless WebP: usually the fewest bytes, the most CPU

A tiny header carries shape and dtype for ``raw``/``zlib``; image formats carry
their own shape.
"""

import struct
import time
import zlib

import cv2
import numpy as np

ENCODINGS = ("raw", "zlib", "png1", "png3", "png9", "webp")
_HEADER = struct.Struct("<4sHHB")  # magic, height, width, channels
_MAGIC = b"KYC1"


def encode(rgb: np.ndarray, encoding: str) -> bytes:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 image.")
    if encoding in ("raw", "zlib"):
        header = _HEADER.pack(_MAGIC, rgb.shape[0], rgb.shape[1], rgb.shape[2])
        body = np.ascontiguousarray(rgb).tobytes()
        return header + (body if encoding == "raw" else zlib.compress(body, 1))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if encoding.startswith("png"):
        ok, data = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, int(encoding[3:])])
    elif encoding == "webp":
        ok, data = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])  # >100 means lossless
    else:
        raise ValueError(f"Unknown encoding: {encoding!r}")
    if not ok:
        raise RuntimeError(f"Encoding failed: {encoding}")
    return data.tobytes()


def decode(payload: bytes, encoding: str) -> np.ndarray:
    if encoding in ("raw", "zlib"):
        magic, height, width, channels = _HEADER.unpack_from(payload)
        if magic != _MAGIC:
            raise ValueError("Bad raw payload header.")
        body = payload[_HEADER.size:]
        if encoding == "zlib":
            body = zlib.decompress(body)
        return np.frombuffer(body, np.uint8).reshape(height, width, channels).copy()
    if encoding not in ENCODINGS:
        raise ValueError(f"Unknown encoding: {encoding!r}")
    bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Image payload could not be decoded.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def timed_decode(payload: bytes, encoding: str) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    image = decode(payload, encoding)
    return image, (time.perf_counter() - start) * 1000
