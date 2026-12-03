"""RGB colour baseline for visibility preflight, not a general object detector.

No simulator, segmentation IDs, contact state, gripper feedback, or scene
coordinates enter this module. Single-frame absence cannot prove grasp failure.
"""
import numpy as np


def largest_component(mask):
    """Largest 4-connected region; equal areas choose the first row-major pixel.

    Union row runs instead of visiting every foreground pixel in Python.
    This preserves the original BFS connectivity and deterministic tie rule.
    """
    h, w = mask.shape
    out = np.zeros_like(mask)
    edges = np.diff(np.pad(np.asarray(mask, dtype=np.int8), ((0,0),(1,1))), axis=1)
    ys, starts = np.where(edges == 1)
    ends = np.where(edges == -1)[1]
    n = len(starts)
    if not n:
        return out
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    row_boundaries = np.searchsorted(ys, np.arange(h+1))
    for y in range(1, h):
        previous_start, previous_end = row_boundaries[y-1:y+1]
        j = int(previous_start)
        for i in range(int(row_boundaries[y]), int(row_boundaries[y+1])):
            while j < previous_end and ends[j] <= starts[i]:
                j += 1
            k = j
            while k < previous_end and starts[k] < ends[i]:
                a, b = root(i), root(k)
                if a != b:
                    parent[max(a,b)] = min(a,b)
                k += 1
    labels = np.fromiter((root(i) for i in range(n)), dtype=np.intp, count=n)
    areas = np.zeros(n, dtype=np.int64)
    np.add.at(areas, labels, ends-starts)
    largest = int(np.argmax(areas))
    for i in np.flatnonzero(labels == largest):
        out[ys[i], starts[i]:ends[i]] = True
    return out


def expand_twofold(reduced, shape):
    """Same as two np.repeat calls and a crop, without temporary expansion."""
    out = np.empty(shape, dtype=reduced.dtype)
    for y in (0,1):
        for x in (0,1):
            destination = out[y::2,x::2]
            destination[:] = reduced[:destination.shape[0],:destination.shape[1]]
    return out


def yellow_colour_mask(rgb):
    # Necessary RGB conditions for the original HSV test. No pixel that can
    # pass hue 43..73, saturation >=.42 and value >=.20 is excluded here.
    r,g,b = (rgb[:,:,i] for i in range(3))
    possible = (b < r) & (b < g) & ((r >= 51) | (g >= 51))
    a = rgb[possible].astype(np.float32) / 255
    channels = [a[:,i] for i in range(3)]
    maximum = np.maximum(np.maximum(channels[0], channels[1]), channels[2])
    minimum = np.minimum(np.minimum(channels[0], channels[1]), channels[2])
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    nonzero = delta > .001
    for channel, offset, u, v in ((0,0,1,2),(1,2,2,0),(2,4,0,1)):
        choose = nonzero & (channels[channel] == maximum)
        hue[choose] = 60 * (((channels[u]-channels[v])[choose] / delta[choose]) + offset)
    hue %= 360
    sat = delta / np.maximum(maximum, .001)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[possible] = (hue >= 43) & (hue <= 73) & (sat >= .42) & (maximum >= .20)
    return mask


def yellow_mask(rgb):
    # Evaluate RGB pixels before 2x downsampling; hues are in degrees.
    mask = yellow_colour_mask(rgb)
    reduced = largest_component(mask[::2, ::2])
    return expand_twofold(reduced, rgb.shape[:2]) & mask


def camera_pose(q_deg, calibration):
    out = np.eye(4)
    for origin, q in zip(calibration["sdk0_modified_dh_origins"], np.radians(q_deg)):
        c, s = np.cos(q), np.sin(q)
        rz = np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
        out = out @ np.asarray(origin) @ rz
    return out @ np.asarray(calibration["T_sdk_flange_from_rgb_optical"])


def inspect(packet, calibration, temporal_continuity=False):
    mask = yellow_mask(packet.rgb)
    y, x = np.where(mask)
    n = len(x)
    visible = n >= 32
    out = dict(frame_id=packet.meta["frame_id"], object_rgb_detected=visible,
               colour_candidate_pixels=n, temporal_continuity=bool(temporal_continuity),
               empty_grasp="UNKNOWN", slip="UNKNOWN", misplacement="UNKNOWN",
               task_success="UNKNOWN", box_localization="NOT_IMPLEMENTED",
               target_localization_ready=False,
               object_surface_point_base_m=None, object_surface_point_camera_m=None,
               warning="colour baseline; visible surface centroid is not a grasp centre")
    if not visible:
        out.update(depth_status="NO_RGB_CANDIDATE", next_action="HOLD_AND_REOBSERVE",
                   reason="target may be occluded or outside field of view; absence is not empty grasp")
        return out
    out["bbox_xyxy_px"] = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
    out["touches_image_boundary"] = bool(x.min() < 2 or y.min() < 2 or x.max() >= mask.shape[1]-2 or y.max() >= mask.shape[0]-2)
    valid = mask & np.isfinite(packet.depth_m)
    vy, vx = np.where(valid)
    out["valid_object_depth_pixels"] = len(vx)
    out["valid_object_depth_fraction"] = float(len(vx) / n)
    if len(vx) < 24 or len(vx)/n < .25:
        out.update(depth_status="UNKNOWN_INVALID_OR_TOO_NEAR", next_action="HOLD_AND_REOBSERVE",
                   reason="RGB candidate present but depth insufficient; cannot infer empty grasp")
        return out
    z = packet.depth_m[vy,vx]
    k = np.asarray(calibration["K_rectified"])
    points = np.column_stack(((vx-k[0,2])*z/k[0,0], (vy-k[1,2])*z/k[1,1], z))
    point = np.median(points, axis=0)
    pose = camera_pose(packet.q_deg, calibration)
    out.update(depth_status="SURFACE_POINT_AVAILABLE", next_action="PLAN_OBSERVATION_ONLY",
               reason="single frame supports a surface position, not grasp, slip or placement verification",
               object_surface_point_camera_m=point.tolist(),
               object_surface_point_base_m=(pose[:3,:3]@point+pose[:3,3]).tolist())
    if out["touches_image_boundary"] or out["valid_object_depth_fraction"] < .6:
        out.update(next_action="HOLD_AND_REOBSERVE", reason="partial target surface only; do not use its centroid as a grasp centre")
    else:
        out["target_localization_ready"] = True
    return out
