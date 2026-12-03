"""Causal RGB object-to-finger evidence. No grasp/slip outcome oracle.

Static CAD envelopes locate search regions; actual reference anchors come
from visible grey finger pixels. Depth and finger encoders are never used.
Stable image evidence alone cannot prove a grasp, so outcome heads remain
UNKNOWN until a separately verified action/state machine is connected.
"""
import numpy as np
from .contract import StreamGuard
from .perception import yellow_mask,largest_component,camera_pose,expand_twofold


def finger_search_rois(calibration,known_robot):
    inverse=np.linalg.inv(np.asarray(calibration['T_sdk_flange_from_rgb_optical']))
    k=np.asarray(calibration['K_rectified']);w,h=calibration['width'],calibration['height'];rois=[]
    for geom in known_robot['geometries']:
        if 'full_travel_envelope' not in geom['name']:continue
        size=np.array(geom['size']);centre=np.array(geom['position'])
        points=np.array([[x,y,z] for x in (-size[0],size[0]) for y in (-size[1],size[1]) for z in (-size[2],size[2])])+centre
        points=points@inverse[:3,:3].T+inverse[:3,3];points=points[points[:,2]>.005]
        pixels=points@k.T;pixels=pixels[:,:2]/pixels[:,2,None]
        lo=np.floor(pixels.min(axis=0)-12);hi=np.ceil(pixels.max(axis=0)+12)
        roi=[max(0,int(lo[0])),max(0,int(lo[1])),min(w,int(hi[0])+1),min(h,int(hi[1])+1)]
        if roi[0]<roi[2] and roi[1]<roi[3]:rois.append(roi)
    if len(rois)!=2:raise ValueError('two visible finger search envelopes are required')
    return sorted(rois,key=lambda r:r[0])


def sorted_linear_quantile(xs,q):
    """NumPy's default linear interpolation for already sorted pixel indices."""
    position=(len(xs)-1)*q;lo=int(position);hi=min(lo+1,len(xs)-1);t=position-lo
    a,b=int(xs[lo]),int(xs[hi]);difference=b-a
    return float(a+difference*t if t<.5 else b-difference*(1-t))


def rgb_finger_reference(rgb,rois):
    h,w=rgb.shape[:2]
    # Keep the original global even-pixel sampling grid while removing rows
    # and columns that are zero outside both fixed search ROIs.
    xlo=2*(min(r[0] for r in rois)//2);xhi=min(w,2*((max(r[2] for r in rois)+1)//2))
    ylo=2*(min(r[1] for r in rois)//2);yhi=min(h,2*((max(r[3] for r in rois)+1)//2))
    crop=rgb[ylo:yhi,xlo:xhi]
    maximum=np.maximum(np.maximum(crop[:,:,0],crop[:,:,1]),crop[:,:,2])
    minimum=np.minimum(np.minimum(crop[:,:,0],crop[:,:,1]),crop[:,:,2])
    grey=(maximum>=24)&(maximum<=230)&((maximum-minimum)<=np.maximum(13,maximum*.16))
    search=np.zeros_like(grey)
    for x1,y1,x2,y2 in rois:search[y1-ylo:y2-ylo,x1-xlo:x2-xlo]=True
    reduced=(grey&search)[::2,::2];components=[]
    for _ in range(2):
        component=largest_component(reduced);reduced=reduced&~component
        expanded=expand_twofold(component,grey.shape)&grey&search
        yy,xx=np.where(expanded);yy=yy+ylo;xx=xx+xlo
        if not len(xx):return dict(valid=False,status='UNKNOWN_FINGER_REFERENCE',grey_pixels=[])
        components.append((float(np.median(xx)),expanded))
    components.sort(key=lambda item:item[0])
    anchors=[];counts=[]
    for side,roi in enumerate(rois):
        x1,y1,x2,y2=roi;component=components[side][1]
        yy,xx=np.where(component);yy=yy+ylo;xx=xx+xlo;inside=(xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)
        if np.mean(inside)<.6:return dict(valid=False,status='UNKNOWN_FINGER_ENVELOPE_MATCH',grey_pixels=counts)
        count=int(component.sum());counts.append(count);edges=[]
        for y in range(max(y1,int(h*.86)),min(y2,int(h*.97))):
            xs=np.where(component[y-ylo])[0]+xlo
            if len(xs)>=3:edges.append(sorted_linear_quantile(xs,.95 if side==0 else .05))
        minimum_rows=max(3,int(h*.025))
        if count<max(40,int(w*h*.00008)) or len(edges)<minimum_rows:
            return dict(valid=False,status='UNKNOWN_FINGER_REFERENCE',grey_pixels=counts)
        anchors.append(float(np.median(edges)))
    gap=anchors[1]-anchors[0]
    if gap<max(8,w*.02) or gap>w*.8:
        return dict(valid=False,status='UNKNOWN_AMBIGUOUS_FINGER_GAP',anchors_x_px=anchors,grey_pixels=counts)
    return dict(valid=True,status='RGB_FINGERS_VISIBLE',anchors_x_px=anchors,gap_px=gap,
                centre_px=[float(np.mean(anchors)),h*.915],grey_pixels=counts)


class RelativeTracker:
    def __init__(self,calibration,rois,baseline_seconds=.4,shift_threshold=.08,stable_threshold=.03,confirm_seconds=.2):
        self.calibration=calibration;self.rois=rois;self.guard=StreamGuard()
        self.baseline_ns=int(baseline_seconds*1e9);self.confirm_ns=int(confirm_seconds*1e9)
        self.shift_threshold=shift_threshold;self.stable_threshold=stable_threshold
        self.session=None;self.history=[];self.reference=None;self.shift_since=None;self.last_area=None;self.unknown_since=None

    def reset_evidence(self):
        self.history=[];self.reference=None;self.shift_since=None;self.last_area=None;self.unknown_since=None

    def visibility_lost(self,now):
        self.shift_since=None
        if self.unknown_since is None:self.unknown_since=now
        elif now-self.unknown_since>=300_000_000:self.reset_evidence();self.unknown_since=now

    def update(self,packet):
        meta=packet.meta;now=meta['rgb_time_ns'];continuous=self.guard.accept(packet)
        new_session=meta['session_id']!=self.session
        if new_session:self.session=meta['session_id'];self.reset_evidence()
        elif not continuous:
            self.reset_evidence()
            return self.unknown(meta,'UNKNOWN_TIME_GAP')
        gripper=rgb_finger_reference(packet.rgb,self.rois)
        mask=yellow_mask(packet.rgb);y,x=np.where(mask);area=len(x)
        if not gripper['valid']:
            self.visibility_lost(now);return self.unknown(meta,gripper['status'],gripper=gripper,object_pixels=area)
        if area<max(80,int(packet.rgb.shape[0]*packet.rgb.shape[1]*.00012)):
            self.visibility_lost(now);self.last_area=None
            return self.unknown(meta,'UNKNOWN_OBJECT_OR_OCCLUSION',gripper=gripper,object_pixels=area)
        if self.unknown_since is not None and now-self.unknown_since>=300_000_000:self.reset_evidence()
        self.unknown_since=None
        centre=np.array([np.median(x),np.median(y)]);gap=gripper['gap_px']
        relative=(centre-np.asarray(gripper['centre_px']))/gap
        scale=np.sqrt(area)/gap
        clipped=bool(x.min()<2 or y.min()<2 or x.max()>=packet.rgb.shape[1]-2 or y.max()>=packet.rgb.shape[0]-2)
        aspect=float((x.max()-x.min()+1)/(y.max()-y.min()+1))
        out=dict(frame_id=meta['frame_id'],session_id=self.session,sequence=meta['sequence'],time_ns=now,
             status='BASELINE_BUILDING',gripper=gripper,object_pixels=area,
             object_visible_fragment_centre_px=centre.tolist(),object_bbox_xyxy_px=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
             object_fragment_clipped=clipped,relative_position=relative.tolist(),relative_scale=float(scale),
             grasp_confirmed='UNKNOWN',empty_grasp='UNKNOWN',slip_confirmed='UNKNOWN',placement_success='UNKNOWN')
        if self.reference is None:
            self.history.append((now,relative,scale,gap,packet.q_deg.copy(),aspect,np.asarray(gripper['centre_px']),centre,clipped))
            if now-self.history[0][0]>=self.baseline_ns and len(self.history)>=4:
                reference_gap=float(np.median([r[3] for r in self.history]));reference_centre=np.median([r[6] for r in self.history],axis=0)
                self.reference=dict(position=(np.median([r[7] for r in self.history],axis=0)-reference_centre)/reference_gap,
                    centre=reference_centre,scale=float(np.median([r[2] for r in self.history])),gap=reference_gap,q=self.history[-1][4],
                    aspect=float(np.median([r[5] for r in self.history])),clipped=bool(any(r[8] for r in self.history)))
            self.last_area=area;return out
        relative=(centre-self.reference['centre'])/self.reference['gap'];scale=np.sqrt(area)/self.reference['gap']
        out['relative_position']=relative.tolist();out['relative_scale']=float(scale)
        out['reference_frame']='initial_RGB_fingers_in_wrist_fixed_camera'
        out['finger_gap_ratio']=float(gap/self.reference['gap'])
        out['finger_aperture_changed_RGB']=bool(abs(gap/self.reference['gap']-1)>.30)
        displacement=float(np.linalg.norm(relative-self.reference['position']))
        out['displacement_in_gap_units']=displacement
        out['scale_ratio']=float(scale/self.reference['scale'])
        camera=camera_pose(packet.q_deg,self.calibration);baseline=camera_pose(self.reference['q'],self.calibration)
        angle=np.degrees(np.arccos(np.clip((np.trace(camera[:3,:3].T@baseline[:3,:3])-1)/2,-1,1)))
        out['camera_rotation_from_q_since_baseline_deg']=float(angle)
        sudden_area_drop=self.last_area is not None and area<self.last_area*.65
        self.last_area=area
        became_unclipped=self.reference['clipped'] and not clipped
        if not .65<=aspect/self.reference['aspect']<=1.5 and not became_unclipped:
            self.shift_since=None;out['status']='UNKNOWN_OBJECT_SHAPE_OR_OCCLUSION'
        elif sudden_area_drop:
            self.shift_since=None;out['status']='UNKNOWN_ABRUPT_VISIBILITY_CHANGE'
        elif displacement>=self.shift_threshold:
            if self.shift_since is None:self.shift_since=now
            out['status']='RELATIVE_SHIFT_CANDIDATE' if now-self.shift_since>=self.confirm_ns else 'RELATIVE_SHIFT_PENDING'
            if out['status']=='RELATIVE_SHIFT_CANDIDATE' and angle>.5:out['status']='RELATIVE_SHIFT_EGOMOTION_UNRESOLVED'
        elif displacement<=self.stable_threshold:
            self.shift_since=None;out['status']='RELATIVE_STABLE_VISIBLE'
        else:
            self.shift_since=None;out['status']='RELATIVE_POSITION_UNCERTAIN'
        return out

    def unknown(self,meta,status,**features):
        return dict(frame_id=meta['frame_id'],session_id=meta['session_id'],sequence=meta['sequence'],time_ns=meta['rgb_time_ns'],
                    status=status,grasp_confirmed='UNKNOWN',empty_grasp='UNKNOWN',slip_confirmed='UNKNOWN',placement_success='UNKNOWN',**features)
