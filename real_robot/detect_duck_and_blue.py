"""Detect yellow duck and blue platform in 3D robot base frame from Gemini2 RGB-D."""
import json, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'observation_sparse'))
from time_offset_offline import fk_sdk_dh0

TRIAL = Path(__file__).resolve().parent
BASE = TRIAL.parent
OBS = TRIAL / 'observation_sparse'


def largest_cc_mask(mask, min_area=200):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best_id, best_area = -1, 0
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area > best_area and area >= min_area:
            best_area = area
            best_id = cid
    if best_id < 0:
        return np.zeros_like(mask, dtype=bool), 0
    return (labels == best_id), best_area


def detect_scene_objects(raw_jpg: Path, depth_npz: Path, q_deg, out_ann: Path = None):
    im = cv2.imread(str(raw_jpg))
    z = np.load(depth_npz)
    raw = z['depth_raw']
    scale = float(z['depth_scale_mm'])

    X = np.array(json.loads((OBS / 'handeye.json').read_text())['T_flange_from_RGB'])
    factory = json.loads((OBS / 'factory_extrinsic.json').read_text())
    cap_proto = json.loads((OBS / 'latest_capture_receipt.json').read_text())
    cap = json.loads((Path(cap_proto['capture_job']) / 'capture.json').read_text())
    rgb_i = cap['RGB_profile']['intrinsic']
    dep_i = cap['depth_profile']['intrinsic']
    T_base_cam = fk_sdk_dh0(q_deg) @ X

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    # Yellow duck mask (largest connected component)
    y_raw = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 70)
    # Exclude far top wall/border (y < 140)
    y_raw[:140, :] = False
    y_mask, y_area = largest_cc_mask(y_raw, min_area=150)

    # Blue platform mask (navy blue notebook/platform: H in [95, 132], S >= 50, V in [35, 175])
    b_raw = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 132) & (hsv[:, :, 1] >= 50) & (hsv[:, :, 2] >= 35) & (hsv[:, :, 2] <= 175)
    b_raw[:140, :] = False
    b_mask, b_area = largest_cc_mask(b_raw, min_area=1500)

    # Project valid depth pixels into RGB & base frame
    R_fd = np.array(factory['forward']['R'], dtype=np.float64).reshape(3, 3)
    t_fd = np.array(factory['forward']['t_mm'], dtype=np.float64) / 1000.0
    ys, xs = np.nonzero((raw > 80) & (raw < 1100))
    zs_d = raw[ys, xs].astype(np.float64) * (scale / 1000.0)
    xd = (xs - dep_i['cx']) * zs_d / dep_i['fx']
    yd = (ys - dep_i['cy']) * zs_d / dep_i['fy']
    pts_d = np.stack([xd, yd, zs_d], axis=1)
    pts_rgb = (pts_d @ R_fd.T) + t_fd
    u_rgb = np.round(rgb_i['fx'] * (pts_rgb[:, 0] / pts_rgb[:, 2]) + rgb_i['cx']).astype(int)
    v_rgb = np.round(rgb_i['fy'] * (pts_rgb[:, 1] / pts_rgb[:, 2]) + rgb_i['cy']).astype(int)
    in_img = (u_rgb >= 0) & (u_rgb < 1280) & (v_rgb >= 0) & (v_rgb < 720)
    u_rgb, v_rgb, pts_rgb = u_rgb[in_img], v_rgb[in_img], pts_rgb[in_img]
    pts_base = (pts_rgb @ T_base_cam[:3, :3].T) + T_base_cam[:3, 3]

    # Filter workspace box in base frame
    in_ws = (pts_base[:, 0] > 0.12) & (pts_base[:, 0] < 0.58) & (pts_base[:, 1] > -0.35) & (pts_base[:, 1] < 0.35) & (pts_base[:, 2] > -0.05) & (pts_base[:, 2] < 0.15)
    u_rgb, v_rgb, pts_base = u_rgb[in_ws], v_rgb[in_ws], pts_base[in_ws]

    def summarize_3d(pts, mask2d, area2d):
        if area2d == 0:
            return None
        ys2, xs2 = np.nonzero(mask2d)
        info = {
            'area_px': int(area2d),
            'uv_centroid': [round(float(xs2.mean()), 1), round(float(ys2.mean()), 1)],
            'uv_bbox': [int(xs2.min()), int(ys2.min()), int(xs2.max()), int(ys2.max())],
        }
        if len(pts) >= 20:
            p05 = np.percentile(pts, 5, axis=0)
            med = np.median(pts, axis=0)
            p95 = np.percentile(pts, 95, axis=0)
            info.update({
                'num_3d_pts': int(len(pts)),
                'p05_m': [round(float(x), 4) for x in p05],
                'median_m': [round(float(x), 4) for x in med],
                'p95_m': [round(float(x), 4) for x in p95],
                'center_xy_m': [round(float(0.5 * (p05[0] + p95[0])), 4), round(float(0.5 * (p05[1] + p95[1])), 4)],
                'span_mm': [round(float((p95[i] - p05[i]) * 1000.0), 1) for i in range(3)],
            })
        else:
            info['num_3d_pts'] = int(len(pts))
        return info

    duck_pts = pts_base[y_mask[v_rgb, u_rgb]]
    blue_pts = pts_base[b_mask[v_rgb, u_rgb]]
    # White tabletop points: outside duck & blue, low saturation
    white_mask = (~y_mask) & (~b_mask) & (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 100)
    white_pts = pts_base[white_mask[v_rgb, u_rgb]]
    table_z = round(float(np.median(white_pts[:, 2])), 4) if len(white_pts) >= 100 else -0.011

    duck_info = summarize_3d(duck_pts, y_mask, y_area)
    blue_info = summarize_3d(blue_pts, b_mask, b_area)

    if out_ann is not None:
        ann = im.copy()
        if duck_info:
            x1, y1, x2, y2 = duck_info['uv_bbox']
            cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 255, 255), 2)
            lbl = f"DUCK {duck_info.get('median_m')}"
            cv2.putText(ann, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if blue_info:
            x1, y1, x2, y2 = blue_info['uv_bbox']
            cv2.rectangle(ann, (x1, y1), (x2, y2), (255, 160, 40), 2)
            lbl = f"BLUE_PLATFORM center={blue_info.get('center_xy_m')} z_top={blue_info.get('median_m',[None,None,None])[2]}"
            cv2.putText(ann, lbl, (max(10, x1 - 40), max(45, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 60), 2)
        cv2.putText(ann, f"table_z={table_z}m", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imwrite(str(out_ann), ann)

    return {'table_z_m': table_z, 'duck': duck_info, 'blue_platform': blue_info}


if __name__ == '__main__':
    d = Path(sys.argv[1])
    tag = sys.argv[2]
    summary = json.loads((d / f'{tag}_summary.json').read_text())
    res = detect_scene_objects(d / f'{tag}_raw.jpg', d / f'{tag}_depth.npz', summary['q_deg'], d / f'{tag}_detected.jpg')
    (d / f'{tag}_detected.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(res, indent=2))