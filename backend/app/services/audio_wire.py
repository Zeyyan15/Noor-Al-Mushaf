"""Wire-format conversion for API-03 audio bodies (Implementation Phase 1, A6).

The browser sends RFC 2586 ``audio/L16``: signed 16-bit samples, **big-endian**
(``D-033``). Everything behind the API uses ``pcm_s16le`` (``AudioChunk``). This
module is the single place where the byte order is converted, exactly once per
chunk, in memory. Nothing here logs, stores or copies the samples elsewhere.
"""

from __future__ import annotations

import numpy as np

from ml.tracking.contracts import BYTES_PER_SAMPLE


def l16_big_endian_to_pcm_s16le(body: bytes) -> bytes:
    """Convert whole big-endian 16-bit samples to little-endian bytes.

    The caller has already checked that ``len(body)`` is a non-zero multiple of
    two. Values are reinterpreted, never rescaled or clipped, so the conversion
    is exact and independent of the host's own byte order.
    """
    if len(body) % BYTES_PER_SAMPLE:
        raise ValueError("body is not whole 16-bit samples")
    return np.frombuffer(body, dtype=">i2").astype("<i2").tobytes()
