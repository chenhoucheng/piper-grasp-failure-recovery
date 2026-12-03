"""Offline wrist RGB-D surface review. It never returns an executable grasp."""
import cv2,numpy as np
from geometry_math import camera,native_points,fit_plane
from color_baseline import yellow_mask

def project_native(raw,scale,depth_profile,RGB_profile,factory):
    points=native_points(raw,scale,depth_profile)
    points=points@np.array(factory['forward']['R'],float).T+np.array(factory['forward']['t_mm'],float)/1000
    points=points[np.isfinite(points).all(1)&(points[:,2]>=.15)&(points[:,2]<=1.5)]
    K,D=camera(RGB_profile)
    uv=cv2.projectPoints(points,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    return points,uv

def inspect_scene(im,raw,scale,RGB_profile,depth_profile,factory,T_base_RGB):
    out={'object_rgb_detected':False,'surface_position_available':False,'motion_admitted':False,
         'grasp_point_validated':False,'physical_TCP_verified':False,
         'empty_grasp':'UNKNOWN','slip':'UNKNOWN','misplacement':'UNKNOWN','task_success':'UNKNOWN',
         'scope':'static visible-surface and local support-plane candidate; no executable grasp'}
    ann=im.copy();mask=yellow_mask(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));yy,xx=np.where(mask)
    out['yellow_candidate_pixels']=len(xx)
    if len(xx)<100:out['reason']='NO_SUFFICIENT_YELLOW_CANDIDATE';return out,ann
    box=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())];out.update(object_rgb_detected=True,bbox_xyxy_px=box)
    H,W=mask.shape
    if box[0]<3 or box[1]<3 or box[2]>=W-3 or box[3]>=H-3:
        out['reason']='CANDIDATE_CUT_BY_IMAGE_BOUNDARY';return out,ann
    points,uv=project_native(raw,scale,depth_profile,RGB_profile,factory)
    pix=np.rint(uv).astype(int);inside=(pix[:,0]>=0)&(pix[:,0]<W)&(pix[:,1]>=0)&(pix[:,1]<H)
    pix=pix[inside];points=points[inside];uv=uv[inside]
    # Keep the nearest native depth sample at each projected RGB pixel, without filling holes.
    labels=pix[:,1]*W+pix[:,0];order=np.argsort(points[:,2],kind='stable');_,first=np.unique(labels[order],return_index=True);take=order[first]
    pix=pix[take];points=points[take];uv=uv[take]
    inner=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    body=inner[pix[:,1],pix[:,0]]
    # The surrounding ring is only a local support-surface candidate, never a global obstacle map.
    x0,y0,x1,y1=box;pad=max(100,min(180,2*(x1-x0)));roi=[max(0,x0-pad),max(0,y0-pad),min(W,x1+pad),min(H,y1+pad)]
    expanded=cv2.dilate(mask.astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);neutral=(hsv[:,:,1]<65)&(hsv[:,:,2]>65)
    region=(pix[:,0]>=roi[0])&(pix[:,0]<roi[2])&(pix[:,1]>=roi[1])&(pix[:,1]<roi[3])
    table=region&neutral[pix[:,1],pix[:,0]]&~expanded[pix[:,1],pix[:,0]]
    local=points[table]
    out.update(local_support_ROI_xyxy_px=roi,local_support_depth_points=len(local),candidate_depth_points=int(body.sum()))
    cv2.rectangle(ann,(x0,y0),(x1,y1),(0,255,255),2);cv2.rectangle(ann,tuple(roi[:2]),tuple(roi[2:]),(255,180,0),1)
    if len(local)<1000 or body.sum()<30:
        out['reason']='INSUFFICIENT_NATIVE_DEPTH_SUPPORT';return out,ann
    # Bound cost deterministically while sampling the full local ring.
    local_fit=local[np.linspace(0,len(local)-1,min(len(local),12000)).astype(int)]
    n,d,fraction=fit_plane(local_fit)
    if n@np.median(local_fit,axis=0)>0:n=-n;d=-d
    residual=abs(local@n+d);plane_mask=residual<.005
    inlier_fraction=float(plane_mask.mean())
    out['support_plane_RGB']={'normal':n.tolist(),'offset_m':float(d),'inlier_fraction_5mm':inlier_fraction,
        'inlier_median_residual_mm':float(np.median(residual[plane_mask])*1000),
        'all_ring_P95_residual_mm':float(np.percentile(residual,95)*1000),
        'fit_is_not_independent_absolute_accuracy':True}
    if inlier_fraction<.80:out['reason']='LOCAL_SUPPORT_NOT_A_SINGLE_RELIABLE_PLANE';return out,ann
    T=np.asarray(T_base_RGB,float);nb=T[:3,:3]@n;db=float(d-nb@T[:3,3])
    out['support_plane_base_estimate']={'normal':nb.tolist(),'offset_m':db,
        'base_Z_tilt_deg':float(np.degrees(np.arccos(np.clip(nb[2],-1,1)))),
        'z_at_base_xy_zero_m':float(-db/nb[2])if abs(nb[2])>.5 else None,'absolute_base_accuracy_verified':False}
    obj=points[body];height=obj@n+d
    above=(height>.004)&(height<.09);obj=obj[above];height=height[above]
    out['above_support_candidate_points']=len(obj)
    if len(obj)<30:out['reason']='YELLOW_REGION_HAS_NO_SUPPORTED_RAISED_SURFACE';return out,ann
    centroid=np.median(obj,axis=0);world=centroid@T[:3,:3].T+T[:3,3]
    low,high=np.percentile(height,[5,95]);body_selector=(height>=max(.008,low))&(height<=max(.018,.65*high))
    # No attempt to infer the hidden centre of the duck or a physical TCP from a visible surface.
    out.update(surface_position_available=True,reason='VISIBLE_SURFACE_ONLY_NOT_A_GRASP_CENTRE',
        visible_surface_centroid_RGB_m=centroid.tolist(),visible_surface_centroid_base_m=world.tolist(),
        visible_height_P05_P95_mm=[float(low*1000),float(high*1000)],
        visible_cloud_extent_RGB_mm=(np.percentile(obj,95,axis=0)-np.percentile(obj,5,axis=0)).tolist(),
        body_surface_anchor_available=bool(body_selector.sum()>=20),body_surface_points=int(body_selector.sum()),
        extent_units_note='visible_cloud_extent_RGB_mm is converted to mm below; visible extents do not recover hidden dimensions')
    out['visible_cloud_extent_RGB_mm']=(np.array(out['visible_cloud_extent_RGB_mm'])*1000).tolist()
    K,D=camera(RGB_profile)
    for key,point,col in [('visible_surface_centroid_RGB_m',centroid,(0,255,0))]:
        pt=cv2.projectPoints(point.reshape(1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(2)
        cv2.circle(ann,tuple(np.rint(pt).astype(int)),6,col,2)
    if body_selector.sum()>=20:
        p=np.median(obj[body_selector],axis=0);out['body_surface_anchor_RGB_m']=p.tolist();out['body_surface_anchor_base_m']=(p@T[:3,:3].T+T[:3,3]).tolist()
        pt=cv2.projectPoints(p.reshape(1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(2);cv2.drawMarker(ann,tuple(np.rint(pt).astype(int)),(255,0,255),cv2.MARKER_CROSS,16,2)
    cv2.putText(ann,'STATIC RGB-D REVIEW - NO MOTION / NO GRASP ADMISSION',(15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
    cv2.putText(ann,'Green: visible surface. Magenta: body surface anchor, not hidden grasp centre.',(15,55),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),1)
    cv2.putText(ann,'Duck visible height P05/P95: %.1f / %.1f mm'%(low*1000,high*1000),(15,80),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
    return out,ann
