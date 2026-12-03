"""RGB object/finger relation in the fixed wrist camera; target depth may be blind."""
import numpy as np
from simulation.sensor_only.perception import yellow_mask
from simulation.sensor_only.rgb_relative_tracking import rgb_finger_reference


def hand_signature(packet,rois):
    mask=yellow_mask(packet.rgb);y,x=np.where(mask)
    fingers=rgb_finger_reference(packet.rgb,rois)
    out=dict(frame_id=packet.meta['frame_id'],session_id=packet.meta['session_id'],
        sequence=packet.meta['sequence'],time_ns=packet.meta['rgb_time_ns'],q_deg=packet.q_deg.tolist(),
        rgb_pixels=len(x),fingers=fingers,scene_rgb_contrast=float(np.std(packet.rgb[::4,::4].astype(float),axis=(0,1)).max()),scene_depth_fraction=float(np.isfinite(packet.depth_m).mean()),
        target_valid_depth_pixels=int((mask&np.isfinite(packet.depth_m)).sum()),usable=False)
    if len(x)<80 or not fingers['valid']:return out
    uv=np.array([np.median(x),np.median(y)]);gap=fingers['gap_px']
    out.update(usable=True,uv=uv.tolist(),relative_position=((uv-fingers['centre_px'])/gap).tolist(),
        relative_scale=float(np.sqrt(len(x))/gap),aspect=float((x.max()-x.min()+1)/(y.max()-y.min()+1)))
    return out


def hand_reference(signatures):
    if len(signatures)<3 or not all(s['usable'] for s in signatures[-3:]):return None
    recent=signatures[-3:];positions=np.asarray([s['relative_position'] for s in recent])
    if np.ptp(positions,axis=0).max()>.03:return None
    return dict(relative_position=np.median(positions,axis=0).tolist(),
        relative_scale=float(np.median([s['relative_scale'] for s in recent])),
        gap_px=float(np.median([s['fingers']['gap_px'] for s in recent])),
        aspect=float(np.median([s['aspect'] for s in recent])),
        source_frame_ids=[s['frame_id'] for s in recent])


def matches_hand(signature,reference):
    if reference is None or not signature['usable']:return False,dict(reason='INSUFFICIENT_RGB_RELATION')
    delta=float(np.linalg.norm(np.asarray(signature['relative_position'])-reference['relative_position']))
    scale=float(signature['relative_scale']/reference['relative_scale'])
    gap=float(signature['fingers']['gap_px']/reference['gap_px']);aspect=float(signature['aspect']/reference['aspect'])
    return bool(delta<=.12 and .8<=scale<=1.25 and .7<=gap<=1.3 and .65<=aspect<=1.5),dict(
        relative_delta_gap_units=delta,relative_scale_ratio=scale,finger_gap_ratio=gap,aspect_ratio=aspect)
