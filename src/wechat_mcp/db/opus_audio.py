# Copyright (C) 2026 wechat-mcp contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""WeChat 4.x OPUS_RAW_V1 voice stream detector and libopus ctypes WAV decoder."""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import io
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple
import wave

from wechat_mcp.private_files import private_output

OPUS_RAW_V1_MAGIC = b"OPUS_RAW_V1"
OPUS_RAW_V1_HASHBANG_MAGIC = b"#!OPUS_RAW_V1"
_OPUS_RAW_V1_MAGICS: Tuple[bytes, ...] = (
    OPUS_RAW_V1_HASHBANG_MAGIC,
    OPUS_RAW_V1_MAGIC,
)
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap on input payload
MAX_DURATION_SECONDS = 600  # 10 minute hard cap on decoded audio
MAX_PACKET_COUNT = 30000  # 30,000 packets (~10 min at 20 ms/frame)
MAX_OPUS_PACKET_BYTES = 4096

VALID_OPUS_SAMPLE_RATES = (8000, 12000, 16000, 24000, 48000)

_LIBOPUS_CANDIDATES: Tuple[str, ...] = (
    "/opt/homebrew/lib/libopus.dylib",
    "/usr/local/lib/libopus.dylib",
)


class OpusDecodeError(ValueError):
    """Raised when an OPUS_RAW_V1 stream is invalid, exceeds caps, or libopus fails."""


class OpusUnavailableError(OpusDecodeError):
    """Raised when the system libopus library is missing or cannot be loaded."""


def _match_opus_magic(buf: bytes) -> Optional[bytes]:
    for magic in _OPUS_RAW_V1_MAGICS:
        if len(buf) >= len(magic) and buf.startswith(magic):
            return magic
    return None


def is_opus_raw_v1(data: bytes) -> bool:
    """Detect WeChat 4.x OPUS_RAW_V1 header / frame stream safely."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return False
    buf = bytes(data)
    return _match_opus_magic(buf) is not None


def find_libopus() -> Optional[str]:
    """Locate libopus shared library on macOS/POSIX hosts."""
    for candidate in _LIBOPUS_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    found = ctypes.util.find_library("opus")
    return found if found else None


def _try_parse_frames(
    payload: bytes, start_offset: int, fmt: str, width: int
) -> Tuple[Optional[List[bytes]], bool]:
    pos = start_offset
    total = len(payload)
    frames: List[bytes] = []
    while pos < total:
        if pos + width > total:
            return None, False
        frame_len = struct.unpack_from(fmt, payload, pos)[0]
        pos += width
        if frame_len <= 0 or frame_len > MAX_OPUS_PACKET_BYTES:
            return None, False
        if pos + frame_len > total:
            return None, False
        frames.append(payload[pos : pos + frame_len])
        pos += frame_len
        if len(frames) > MAX_PACKET_COUNT:
            return None, True
    if pos != total or not frames:
        return None, False
    return frames, False


def parse_opus_raw_v1_frames(data: bytes) -> List[bytes]:
    """Parse length-prefixed Opus packets from an OPUS_RAW_V1 stream."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise OpusDecodeError("OPUS_RAW_V1 input must be bytes")
    payload = bytes(data)
    if not payload:
        raise OpusDecodeError("Empty OPUS_RAW_V1 payload")
    if len(payload) > MAX_AUDIO_BYTES:
        raise OpusDecodeError(
            f"OPUS_RAW_V1 payload exceeds maximum allowed size ({len(payload)} > {MAX_AUDIO_BYTES})"
        )
    magic = _match_opus_magic(payload)
    if magic is None:
        raise OpusDecodeError("Missing OPUS_RAW_V1 magic header")

    base_offset = len(magic)
    if len(payload) <= base_offset:
        raise OpusDecodeError("Truncated OPUS_RAW_V1 stream with no audio frames")

    # WeChat 4.x #!OPUS_RAW_V1 blobs carry a 3-byte sub-header (e.g. 0x02 0x01 0x00)
    # before 2-byte little-endian length-prefixed Opus packets. Keep bare OPUS_RAW_V1
    # offsets intact for backwards compatibility.
    if magic == OPUS_RAW_V1_HASHBANG_MAGIC:
        offsets = [base_offset + 3, base_offset, base_offset + 1, base_offset + 2, base_offset + 4]
        layouts = (("<H", 2), ("<I", 4), (">H", 2), (">I", 4))
    else:
        offsets = [base_offset]
        if payload[base_offset : base_offset + 1] == b"\x00":
            offsets.append(base_offset + 1)
        layouts = (("<I", 4), ("<H", 2), (">I", 4), (">H", 2))

    saw_packet_cap = False
    for offset in offsets:
        if offset >= len(payload):
            continue
        for fmt, width in layouts:
            frames, hit_cap = _try_parse_frames(payload, offset, fmt, width)
            if hit_cap:
                saw_packet_cap = True
            elif frames is not None:
                return frames

    if saw_packet_cap:
        raise OpusDecodeError(
            f"OPUS_RAW_V1 packet count exceeds limit ({MAX_PACKET_COUNT})"
        )
    raise OpusDecodeError("Corrupt or unrecognized OPUS_RAW_V1 frame layout")


def _load_libopus(libopus: Any = None) -> Any:
    if libopus is None:
        lib_path = find_libopus()
        if not lib_path:
            raise OpusUnavailableError("libopus library not found")
        try:
            lib = ctypes.CDLL(lib_path)
        except OSError as exc:
            raise OpusUnavailableError(f"Failed to load libopus ({lib_path}): {exc}") from exc
    elif isinstance(libopus, (str, Path)):
        try:
            lib = ctypes.CDLL(str(libopus))
        except OSError as exc:
            raise OpusUnavailableError(f"Failed to load libopus ({libopus}): {exc}") from exc
    else:
        lib = libopus

    for fn_name in ("opus_decoder_create", "opus_decode", "opus_decoder_destroy"):
        if not hasattr(lib, fn_name):
            raise OpusUnavailableError(f"libopus handle missing required symbol: {fn_name}")

    if isinstance(lib, ctypes.CDLL):
        lib.opus_decoder_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.opus_decoder_create.restype = ctypes.c_void_p
        lib.opus_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.opus_decode.restype = ctypes.c_int
        lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]
        lib.opus_decoder_destroy.restype = None

    return lib


def decode_opus_raw_to_wav(
    data: bytes,
    output_path: Optional[Path | str] = None,
    *,
    sample_rate: int = 16000,
    libopus: Any = None,
) -> Dict[str, Any]:
    """Decode WeChat 4.x OPUS_RAW_V1 frames to 16-bit mono PCM WAV."""
    if isinstance(sample_rate, bool):
        raise OpusDecodeError(f"Invalid Opus sample_rate: {sample_rate!r}")
    try:
        rate = int(sample_rate)
    except (TypeError, ValueError) as exc:
        raise OpusDecodeError(f"Invalid Opus sample_rate: {sample_rate!r}") from exc
    if rate not in VALID_OPUS_SAMPLE_RATES:
        raise OpusDecodeError(
            f"Unsupported Opus sample_rate {rate}; expected one of {VALID_OPUS_SAMPLE_RATES}"
        )

    out_path: Optional[Path] = None
    if output_path is not None:
        out_path = Path(output_path)
        if out_path.is_symlink():
            raise OpusDecodeError(f"Refusing symlink output path: {out_path.name}")

    frames = parse_opus_raw_v1_frames(data)
    lib = _load_libopus(libopus)

    err = ctypes.c_int(0)
    decoder = lib.opus_decoder_create(rate, 1, ctypes.byref(err))
    if err.value != 0 or not decoder:
        raise OpusDecodeError(f"opus_decoder_create failed (error={err.value})")

    max_frame_samples = max(5760, (rate * 120) // 1000)
    max_total_samples = rate * MAX_DURATION_SECONDS
    pcm_buf = (ctypes.c_int16 * max_frame_samples)()
    pcm_chunks: List[bytes] = []
    total_samples = 0

    try:
        for packet in frames:
            pkt_buf = (ctypes.c_ubyte * len(packet)).from_buffer_copy(packet)
            decoded = int(
                lib.opus_decode(
                    decoder,
                    pkt_buf,
                    len(packet),
                    pcm_buf,
                    max_frame_samples,
                    0,
                )
            )
            if decoded < 0:
                raise OpusDecodeError(f"opus_decode failed with error code {decoded}")
            if decoded > max_frame_samples:
                raise OpusDecodeError("opus_decode sample count exceeded frame buffer")
            total_samples += decoded
            if total_samples > max_total_samples:
                raise OpusDecodeError(
                    f"Decoded audio duration exceeds {MAX_DURATION_SECONDS} s limit"
                )
            if decoded > 0:
                pcm_chunks.append(bytes(pcm_buf)[: decoded * 2])
    finally:
        lib.opus_decoder_destroy(decoder)

    if total_samples <= 0:
        raise OpusDecodeError("OPUS_RAW_V1 decoder produced zero audio samples")

    pcm_data = b"".join(pcm_chunks)
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wav_writer:
        wav_writer.setnchannels(1)
        wav_writer.setsampwidth(2)
        wav_writer.setframerate(rate)
        wav_writer.writeframes(pcm_data)
    wav_bytes = wav_buf.getvalue()

    if out_path is not None:
        with private_output(out_path, "wb") as out_fh:
            out_fh.write(wav_bytes)

    duration_ms = int(round(total_samples * 1000.0 / rate))
    result: Dict[str, Any] = {
        "status": "ok",
        "wav_path": str(out_path) if out_path is not None else None,
        "duration_ms": duration_ms,
        "sample_rate": rate,
        "channels": 1,
        "sample_width": 2,
        "packet_count": len(frames),
        "size": len(wav_bytes),
        "sha256": hashlib.sha256(wav_bytes).hexdigest(),
    }
    if out_path is None:
        result["wav_bytes"] = wav_bytes
    return result
