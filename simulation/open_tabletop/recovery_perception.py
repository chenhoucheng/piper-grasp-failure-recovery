"""Known cuboid resting-face hypotheses from wrist RGB-D and measured q6."""
import numpy as np
from simulation.sensor_only.perception import camera_pose,yellow_mask

EDGE_LENGTHS=(.048,.036,.032)
TABLE_Z=-.001


def locate_box(packet,cal):
    mask=yellow_mask(packet.rgb);yy,xx=np.where(mask)
    if len(xx)<100 or min(xx.min(),yy.min(),639-xx.max(),359-yy.max())<3:return None
    valid=mask&np.isfinite(packet.depth_m)&(packet.depth_m>0)
    y,x=np.where(valid)
    if len(x)<80:return None
    k=np.asarray(cal['K_rectified']);z=packet.depth_m[y,x]
    points=np.column_stack(((x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z))
    pose=camera_pose(packet.q_deg,cal);world=points@pose[:3,:3].T+pose[:3,3]
    bins=np.arange(-.02,.30,.001);counts,_=np.histogram(world[:,2],bins)
    peak=int(np.argmax(counts));face=world[(world[:,2]>=bins[peak])&(world[:,2]<bins[peak+1])]
    if len(face)<60:return None
    top=float(np.median(face[:,2]));xy=face[:,:2];candidates=[]
    # Each possible horizontal face is paired with its remaining cuboid height.
    for height in EDGE_LENGTHS:
        dimensions=sorted([e for e in EDGE_LENGTHS if e!=height],reverse=True)
        bottom=top-height;bottom_error=abs(bottom-TABLE_Z)
        if bottom_error>.004:continue
        for yaw in np.arange(-90.,90.,1.):
            a=np.radians(yaw);axes=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            lo,hi=np.quantile(xy@axes,[.01,.99],axis=0);span=hi-lo
            error=float(np.linalg.norm(span-dimensions))
            if error>.004:continue
            center=np.r_[axes@((lo+hi)/2),top-height/2]
            candidates.append(dict(center_m=center.tolist(),top_z_m=top,height_m=height,
                dimensions_xy_m=dimensions,bottom_z_m=bottom,table_error_m=bottom_error,
                yaw_deg=float(yaw),long_axis_xy=axes[:,0].tolist(),face_size_m=span.tolist(),
                fit_error_m=error,frame_id=packet.meta['frame_id'],score=error+bottom_error,
                source='RGB-D horizontal face plus static cuboid dimension hypotheses and measured q6'))
    return min(candidates,key=lambda x:x['score']) if candidates else None


def footprint(body):
    length,width=body['dimensions_xy_m'];axis=np.asarray(body['long_axis_xy'])
    basis=np.column_stack((axis,[-axis[1],axis[0]]))
    corners=np.array([[x,y] for x in [-length/2,length/2] for y in [-width/2,width/2]])
    return corners@basis.T+np.asarray(body['center_m'][:2])
