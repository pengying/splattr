"""Inspect and parse raw Insta360 (.insv) containers and trailing metadata."""

from __future__ import annotations

import json
import re
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Insta360 trailer ends with:
#   [record_data...][record_table...][total_trailer_size: uint32][version: uint32][32-byte magic]
INSTA360_MAGIC = b"8db42d694ccc418790edff439fe026bf"

# Known Insta360 extra-metadata record IDs (low byte = record id, high byte = format)
RECORD_NAMES: dict[int, str] = {
    0x01: "protobuf_metadata",
    0x02: "thumbnail",
    0x03: "imu_gyro_accel",
    0x04: "exposure",
    0x05: "thumbnail_ext",
    0x06: "timestamps",
    0x07: "gps",
    0x08: "star_num",
    0x09: "aa_data",
    0x0A: "highlight",
    0x0B: "gyro_secondary",
    0x0C: "speed",
    0x10: "imu_high_rate",
}


@dataclass
class VideoStreamInfo:
    index: int
    codec: str
    width: int
    height: int
    fps: float
    nb_frames: int
    duration_s: float
    bitrate_bps: int


@dataclass
class AudioStreamInfo:
    index: int
    codec: str
    sample_rate: int
    channels: int
    duration_s: float


@dataclass
class TrailerRecord:
    record_id: int
    record_format: int
    size: int
    offset: int

    @property
    def name(self) -> str:
        return RECORD_NAMES.get(self.record_id, f"unknown_0x{self.record_id:02x}")


@dataclass
class InsvMetadata:
    has_trailer: bool = False
    trailer_version: int | None = None
    trailer_size: int = 0
    camera_model: str | None = None
    lens_offset_strings: list[str] = field(default_factory=list)
    records: list[TrailerRecord] = field(default_factory=list)


@dataclass
class InsvInfo:
    path: Path
    file_size_bytes: int
    duration_s: float
    video_streams: list[VideoStreamInfo]
    audio_streams: list[AudioStreamInfo]
    metadata: InsvMetadata

    @property
    def is_dual_fisheye_single_file(self) -> bool:
        return len(self.video_streams) >= 2


@dataclass
class FrameTelemetry:
    """Per-frame shutter exposure and gyro motion blur parsed from Insta360 v3 trailer."""

    timestamps_s: np.ndarray        # (F,) seconds relative to video frame 0 (first_frame_timestamp)
    shutter_s: np.ndarray           # (F,) exposure duration in seconds
    gyro_rate_rad_s: np.ndarray     # (F,) mean angular speed (rad/s) during exposure
    gyro_vec_rad_s: np.ndarray      # (F, 3) mean angular velocity vector in raw IMU frame
    gyro_cam0_rad_s: np.ndarray     # (F, 3) mean angular velocity vector in OpenCV cam0 frame
    blur_px_3840: np.ndarray        # (F,) estimated rotational motion blur in px @ 3840x3840
    first_frame_ts_us: int = 0      # exact microsecond timestamp of video frame 0 (pb field 24)


def _parse_first_frame_timestamp_us(pb_raw: bytes) -> int | None:
    """Read Insta360 ExtraMetadata protobuf field 24 (`first_frame_timestamp` in microseconds)."""
    i = 0
    n = len(pb_raw)
    while i < n:
        tag = 0
        shift = 0
        while i < n:
            b = pb_raw[i]
            i += 1
            tag |= (b & 0x7F) << shift
            shift += 7
            if not (b & 0x80):
                break
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            val = 0
            shift = 0
            while i < n:
                b = pb_raw[i]
                i += 1
                val |= (b & 0x7F) << shift
                shift += 7
                if not (b & 0x80):
                    break
            if field == 24 and val > 0:
                return int(val)
        elif wire == 1:
            i += 8
        elif wire == 2:
            ln = 0
            shift = 0
            while i < n:
                b = pb_raw[i]
                i += 1
                ln |= (b & 0x7F) << shift
                shift += 7
                if not (b & 0x80):
                    break
            i += ln
        elif wire == 5:
            i += 4
        else:
            break
    return None


def _parse_v3_index_table(f, trailer_start: int, file_size: int) -> list[TrailerRecord]:
    """Parse the Insta360 v3 record index table (record id 0x00 at the end of the trailer)."""
    cursor = file_size - 72
    if cursor - 6 < trailer_start:
        return []
    f.seek(cursor - 6)
    rec_fmt, rec_id, rec_size = struct.unpack("<BBI", f.read(6))
    if rec_id != 0x00 or rec_size < 10 or rec_size > 4096 or (rec_size % 10) != 0:
        return []
    table_start = cursor - 6 - rec_size
    if table_start < trailer_start:
        return []
    f.seek(table_start)
    raw = f.read(rec_size)
    records: list[TrailerRecord] = []
    for i in range(0, len(raw), 10):
        rid, rfmt, rsz, roff = struct.unpack("<BBII", raw[i : i + 10])
        if rsz > 0 and trailer_start + roff + rsz <= file_size:
            records.append(
                TrailerRecord(
                    record_id=rid,
                    record_format=rfmt,
                    size=rsz,
                    offset=trailer_start + roff,
                )
            )
    return records


def parse_insta360_telemetry(
    path: Path,
    *,
    gyro_counts_per_dps: float = 16.384,
    focal_px_3840: float = 1067.0,
) -> FrameTelemetry | None:
    """Extract per-frame shutter exposure (0x04) and 1000Hz IMU gyro motion blur (0x03).

    Returns None if the .insv does not contain parseable exposure + IMU telemetry.
    """
    meta = parse_insta360_trailer(path)
    if not meta.has_trailer:
        return None

    rec_by_id = {r.record_id: r for r in meta.records}
    if 0x03 not in rec_by_id or 0x04 not in rec_by_id:
        return None

    imu_rec = rec_by_id[0x03]
    exp_rec = rec_by_id[0x04]
    if exp_rec.size < 16 or (exp_rec.size % 16) != 0:
        return None

    with path.open("rb") as f:
        f.seek(exp_rec.offset)
        exp_raw = f.read(exp_rec.size)
        f.seek(imu_rec.offset)
        imu_raw = f.read(imu_rec.size)
        pb_raw = b""
        if 0x01 in rec_by_id:
            f.seek(rec_by_id[0x01].offset)
            pb_raw = f.read(rec_by_id[0x01].size)

    exps = np.frombuffer(exp_raw, dtype=[("ts_us", "<i8"), ("shutter_s", "<f8")])
    ts_exp = exps["ts_us"].astype(np.int64)
    shutter = np.clip(exps["shutter_s"].astype(np.float64), 1e-5, 0.25)

    # Align frame 0 exactly to protobuf field 24 (`first_frame_timestamp`), dropping pre-roll frames
    first_ts = _parse_first_frame_timestamp_us(pb_raw) if pb_raw else None
    if first_ts is not None and ts_exp[0] <= first_ts <= ts_exp[-1]:
        t0_us = first_ts
        keep_exp = ts_exp >= (t0_us - 5000)
        ts_exp = ts_exp[keep_exp]
        shutter = shutter[keep_exp]
    else:
        t0_us = int(ts_exp[0])
    timestamps_s = (ts_exp - t0_us) / 1e6

    # Insta360 X4 uses 20-byte records: int64 ts_us + 6x uint16 offset-binary (32768-centered)
    # Older models use 56-byte records: int64 ts_us + 6x float64 (ax,ay,az,gx,gy,gz)
    if len(imu_raw) >= 20 and (len(imu_raw) % 20) == 0:
        imu = np.frombuffer(
            imu_raw,
            dtype=[
                ("ts_us", "<i8"),
                ("a0", "<u2"),
                ("a1", "<u2"),
                ("a2", "<u2"),
                ("g0", "<u2"),
                ("g1", "<u2"),
                ("g2", "<u2"),
            ],
        )
        ts_imu = imu["ts_us"].astype(np.int64)
        gyr_counts = np.stack([imu["g0"], imu["g1"], imu["g2"]], axis=-1).astype(np.float64) - 32768.0
        # Estimate DC bias from the median of the quietest samples
        gyr_bias = np.median(gyr_counts, axis=0)
        gyr_rad_s = np.radians((gyr_counts - gyr_bias) / gyro_counts_per_dps)
    elif len(imu_raw) >= 56 and (len(imu_raw) % 56) == 0:
        imu = np.frombuffer(
            imu_raw,
            dtype=[
                ("ts_us", "<i8"),
                ("ax", "<f8"),
                ("ay", "<f8"),
                ("az", "<f8"),
                ("gx", "<f8"),
                ("gy", "<f8"),
                ("gz", "<f8"),
            ],
        )
        ts_imu = imu["ts_us"].astype(np.int64)
        gyr_rad_s = np.stack([imu["gx"], imu["gy"], imu["gz"]], axis=-1).astype(np.float64)
        gyr_rad_s = gyr_rad_s - np.median(gyr_rad_s, axis=0)
    else:
        return None

    if len(ts_imu) < 10:
        return None

    dt_imu_us = max(100.0, float(np.median(np.diff(ts_imu))))
    idx = np.clip(np.searchsorted(ts_imu, ts_exp), 0, len(ts_imu) - 1)
    omega_mag = np.linalg.norm(gyr_rad_s, axis=-1)

    n_f = len(ts_exp)
    gyro_rate = np.zeros(n_f, dtype=np.float64)
    gyro_vec = np.zeros((n_f, 3), dtype=np.float64)
    blur_px = np.zeros(n_f, dtype=np.float64)

    for i in range(n_f):
        half_win = max(1, int(round((shutter[i] * 1e6 * 0.5) / dt_imu_us)))
        lo = max(0, int(idx[i]) - half_win)
        hi = min(len(ts_imu), int(idx[i]) + half_win + 1)
        w_m = float(omega_mag[lo:hi].mean())
        gyro_rate[i] = w_m
        gyro_vec[i] = gyr_rad_s[lo:hi].mean(axis=0)
        blur_px[i] = w_m * shutter[i] * focal_px_3840

    # Calibrated Insta360 X4 IMU -> OpenCV cam0 angular velocity axis mapping:
    # Verified against COLMAP SfM (corr = 0.988, 16.384 LSB/dps): w_cam0 = [-g_z, -g_x, -g_y]
    gyro_cam0 = np.stack([-gyro_vec[:, 2], -gyro_vec[:, 0], -gyro_vec[:, 1]], axis=-1)

    return FrameTelemetry(
        timestamps_s=timestamps_s,
        shutter_s=shutter,
        gyro_rate_rad_s=gyro_rate,
        gyro_vec_rad_s=gyro_vec,
        gyro_cam0_rad_s=gyro_cam0,
        blur_px_3840=blur_px,
        first_frame_ts_us=t0_us,
    )
def _parse_fps(rate_str: str) -> float:
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(rate_str) if rate_str else 0.0


def probe_streams(path: Path) -> tuple[float, list[VideoStreamInfo], list[AudioStreamInfo]]:
    """Run ffprobe to inspect video and audio streams in an .insv file."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data: dict[str, Any] = json.loads(res.stdout)

    fmt_duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    video_streams: list[VideoStreamInfo] = []
    audio_streams: list[AudioStreamInfo] = []

    for s in data.get("streams", []):
        ctype = s.get("codec_type")
        if ctype == "video":
            video_streams.append(
                VideoStreamInfo(
                    index=int(s["index"]),
                    codec=str(s.get("codec_name", "unknown")),
                    width=int(s.get("width", 0)),
                    height=int(s.get("height", 0)),
                    fps=_parse_fps(str(s.get("avg_frame_rate") or s.get("r_frame_rate") or "0")),
                    nb_frames=int(s.get("nb_frames") or 0),
                    duration_s=float(s.get("duration") or fmt_duration),
                    bitrate_bps=int(s.get("bit_rate") or 0),
                )
            )
        elif ctype == "audio":
            audio_streams.append(
                AudioStreamInfo(
                    index=int(s["index"]),
                    codec=str(s.get("codec_name", "unknown")),
                    sample_rate=int(s.get("sample_rate") or 0),
                    channels=int(s.get("channels") or 0),
                    duration_s=float(s.get("duration") or fmt_duration),
                )
            )

    return fmt_duration, video_streams, audio_streams


def parse_insta360_trailer(path: Path) -> InsvMetadata:
    """Parse the proprietary Insta360 metadata trailer appended after the MP4 box."""
    meta = InsvMetadata()
    file_size = path.stat().st_size
    footer_len = 32 + 4 + 4 + 32  # generous minimum
    if file_size < footer_len:
        return meta

    with path.open("rb") as f:
        f.seek(file_size - 32)
        magic = f.read(32)
        if magic != INSTA360_MAGIC:
            return meta

        meta.has_trailer = True
        # Before the 32-byte magic: [total_extra_size: uint32 LE][version: uint32 LE]
        # (Exact header layout: 32 bytes padding/zeros or version + size right before magic)
        f.seek(file_size - 32 - 8)
        extra_size, version = struct.unpack("<II", f.read(8))
        # Sanity check: some firmware swaps/includes extra padding; handle standard layout
        if extra_size == 0 or extra_size > file_size:
            f.seek(file_size - 32 - 40)
            tail_bytes = f.read(40)
            # Fallback: scan for plausible uint32 trailer size right before magic
            for back in (8, 4, 12, 16, 40):
                val = struct.unpack("<I", tail_bytes[-back : -back + 4])[0]
                if 64 < val < file_size // 2:
                    extra_size = val
                    break

        meta.trailer_version = version
        meta.trailer_size = extra_size

        if extra_size <= 40 or extra_size > file_size:
            return meta

        trailer_start = file_size - extra_size
        # v3 trailers store a 10-byte-per-entry record index table inside record 0x00 right
        # before the 72-byte footer. Prefer that table when present; fall back to backward walk.
        records: list[TrailerRecord] = []
        if version >= 3:
            records = _parse_v3_index_table(f, trailer_start, file_size)
        if not records:
            footer_bytes = 72 if version >= 3 else 40
            cursor = file_size - footer_bytes
            while cursor - 6 >= trailer_start:
                f.seek(cursor - 6)
                rec_fmt, rec_id, rec_size = struct.unpack("<BBI", f.read(6))
                data_start = cursor - 6 - rec_size
                if rec_size == 0 or data_start < trailer_start:
                    break
                records.append(
                    TrailerRecord(
                        record_id=rec_id,
                        record_format=rec_fmt,
                        size=rec_size,
                        offset=data_start,
                    )
                )
                cursor = data_start
                if len(records) > 64:
                    break
            records = list(reversed(records))

        meta.records = records

        # Inspect protobuf metadata record (id == 0x01) for camera model & factory lens offset
        for rec in meta.records:
            if rec.record_id == 0x01 and rec.size < 2_000_000:
                f.seek(rec.offset)
                raw = f.read(rec.size)
                # Extract printable ASCII strings (camera model & lens offset calibration strings)
                strings = re.findall(rb"[ -~]{4,}", raw)
                decoded = [s.decode("ascii", errors="ignore") for s in strings]
                for s in decoded:
                    if "Insta360" in s and meta.camera_model is None:
                        meta.camera_model = s.strip()
                    # Lens offset calibration strings look like "2_123.45_678.90_..."
                    if re.match(r"^\d+_[-\d.]+_[-\d.]+_[-\d.]+_", s):
                        meta.lens_offset_strings.append(s)

    return meta


def inspect_insv(path: Path) -> InsvInfo:
    """Return full stream + Insta360 trailer inspection for an .insv file."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    duration_s, video_streams, audio_streams = probe_streams(path)
    metadata = parse_insta360_trailer(path)

    return InsvInfo(
        path=path,
        file_size_bytes=path.stat().st_size,
        duration_s=duration_s,
        video_streams=video_streams,
        audio_streams=audio_streams,
        metadata=metadata,
    )
