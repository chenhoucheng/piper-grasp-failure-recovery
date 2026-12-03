"""Strict, non-pickle observation wire format shared with a private backend.

Only optical observations, six measured arm angles, and acquisition metadata
cross this boundary. Calibration is static and supplied separately.
"""
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID
import hashlib
import json
import numpy as np

SCHEMA = "wrist_rgbd_q6_v1"
ARRAY_FIELDS = {"rgb", "depth_m", "q_deg"}
META_FIELDS = {"schema", "session_id", "frame_id", "sequence", "rgb_time_ns",
               "depth_time_ns", "joint_time_ns", "received_time_ns", "calibration_sha256"}


class ObservationError(ValueError):
    pass


def calibration_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_array(value, dtype):
    # bytes-backed arrays cannot be made writable again and never alias MjData.
    a = np.asarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape)


@dataclass(frozen=True)
class Packet:
    metadata_json: str
    rgb: np.ndarray
    depth_m: np.ndarray
    q_deg: np.ndarray

    @property
    def meta(self):
        return json.loads(self.metadata_json)


def decode(meta, rgb, depth_m, q_deg, calibration, expected_digest):
    if not isinstance(meta, dict) or set(meta) != META_FIELDS:
        raise ObservationError("observation metadata fields are not allowlisted")
    if meta["schema"] != SCHEMA or meta["calibration_sha256"] != expected_digest:
        raise ObservationError("schema or calibration mismatch")
    for name in ("session_id", "frame_id"):
        try:
            if str(UUID(meta[name])) != meta[name]:
                raise ValueError()
        except (ValueError, TypeError, AttributeError):
            raise ObservationError("IDs must be canonical opaque UUIDs") from None
    for name in ("sequence", "rgb_time_ns", "depth_time_ns", "joint_time_ns", "received_time_ns"):
        if type(meta[name]) is not int or meta[name] < 0:
            raise ObservationError("invalid sequence or timestamp")
    tr, td, tq, now = (meta[n] for n in ("rgb_time_ns", "depth_time_ns", "joint_time_ns", "received_time_ns"))
    if tq > tr or td > tr or now < tr:
        raise ObservationError("future joint/depth feedback or negative receive latency")
    if tr - tq > 30_000_000 or tr - td > 5_000_000 or now - tr > 200_000_000:
        raise ObservationError("stale or unsynchronized observation")
    h, w = calibration["height"], calibration["width"]
    rgb, depth_m, q_deg = np.asarray(rgb), np.asarray(depth_m), np.asarray(q_deg)
    if rgb.dtype != np.uint8 or rgb.shape != (h, w, 3):
        raise ObservationError("RGB must be HxWx3 uint8, channel order RGB")
    if depth_m.dtype != np.float32 or depth_m.shape != (h, w):
        raise ObservationError("depth must be aligned HxW float32 optical-z metres")
    if q_deg.shape != (6,) or not np.issubdtype(q_deg.dtype, np.floating) or not np.isfinite(q_deg).all():
        raise ObservationError("exactly six finite measured arm angles are required")
    if np.isinf(depth_m).any():
        raise ObservationError("invalid depth must be NaN, never infinity")
    valid = np.isfinite(depth_m)
    lo, hi = calibration["depth_working_range_m"]
    if np.any((depth_m[valid] < lo) | (depth_m[valid] > hi)):
        raise ObservationError("out-of-range depth must be invalidated by sensor backend")
    return Packet(json.dumps(meta, sort_keys=True), frozen_array(rgb, np.uint8),
                  frozen_array(depth_m, np.float32), frozen_array(q_deg, np.float64))


def load_packet(path, calibration, digest):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != ARRAY_FIELDS | {"metadata_json"}:
            raise ObservationError("wire fields are not allowlisted")
        meta = json.loads(str(z["metadata_json"].item()))
        return decode(meta, z["rgb"], z["depth_m"], z["q_deg"], calibration, digest)


def save_packet(path, packet, *, compressed=True):
    # Same wire fields and strict decoder. Archive compression is optional for
    # ephemeral local IPC files; no metadata or precision is discarded.
    writer=np.savez_compressed if compressed else np.savez
    writer(path, metadata_json=np.array(packet.metadata_json),
           rgb=packet.rgb, depth_m=packet.depth_m, q_deg=packet.q_deg)


class StreamGuard:
    """Reject duplicate/reordered frames. Gaps explicitly break temporal evidence."""
    def __init__(self, max_gap_ns=150_000_000):
        self.previous = {}
        self.seen_frame_ids = set()
        self.max_gap_ns = max_gap_ns

    def accept(self, packet):
        m = packet.meta
        if m["frame_id"] in self.seen_frame_ids:
            raise ObservationError("duplicate frame UUID")
        previous = self.previous.get(m["session_id"])
        continuous = False
        if previous:
            if m["sequence"] <= previous["sequence"] or m["rgb_time_ns"] <= previous["rgb_time_ns"] or m["frame_id"] == previous["frame_id"]:
                raise ObservationError("duplicate or reordered observation")
            continuous = (m["sequence"] == previous["sequence"] + 1 and
                          m["rgb_time_ns"] - previous["rgb_time_ns"] <= self.max_gap_ns)
        self.previous[m["session_id"]] = m
        self.seen_frame_ids.add(m["frame_id"])
        return continuous
