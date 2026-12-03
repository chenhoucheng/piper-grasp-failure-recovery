"""Offline geometry only: no camera, socket, robot, or control API."""
import cv2,numpy as np

def camera(profile):
 k=profile['intrinsic'];d=profile['distortion']
 if 'BROWN_CONRADY_K6'not in d.get('model',profile.get('model','')):raise ValueError('unsupported distortion model')
 K=np.array([[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1]],float)
 D=np.array([d[n]for n in ['k1','k2','p1','p2','k3','k4','k5','k6']],float)
 return K,D

def rays(pixels,profile):
 K,D=camera(profile);uv=np.asarray(pixels,float).reshape(-1,1,2)
 criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-12)
 xy=(cv2.undistortPointsIter(uv,K,D,None,None,criteria)if hasattr(cv2,'undistortPointsIter')else cv2.undistortPoints(uv,K,D,criteria=criteria)).reshape(-1,2)
 return np.column_stack((xy,np.ones(len(xy))))

def native_points(raw,scale_mm,profile):
 k=profile['intrinsic'];assert raw.shape==(k['height'],k['width'])and scale_mm>0
 yy,xx=np.indices(raw.shape);ray=rays(np.column_stack((xx.ravel(),yy.ravel())),profile)
 z=raw.ravel().astype(float)*scale_mm/1000
 valid=np.isfinite(z)&(z>0)
 return ray[valid]*z[valid,None]

def fit_plane(points):
 if len(points)<1000:raise ValueError('insufficient unfiltered board depth points')
 rng=np.random.default_rng(17);best=None
 for _ in range(80):
  a,b,c=points[rng.choice(len(points),3,replace=False)];n=np.cross(b-a,c-a);length=np.linalg.norm(n)
  if length<1e-7:continue
  n=n/length;d=-n@a;inside=abs(points@n+d)<.005;count=int(inside.sum())
  if best is None or count>best[0]:best=(count,inside)
 if best is None or best[0]<1000:raise ValueError('depth plane not supported')
 p=points[best[1]];ctr=p.mean(0);n=np.linalg.svd(p-ctr,full_matrices=False)[2][-1];d=-n@ctr
 return n,d,float(best[1].mean())

def point_stats(points,R,t):
 n=R[:,2];signed=(points-t)@n;ray=points/points[:,2:];pred=(n@t)/(ray@n);ratio=points[:,2]/pred
 return dict(points=len(points),median_signed_error_m=float(np.median(signed)),median_absolute_error_m=float(np.median(abs(signed))),P95_absolute_error_m=float(np.percentile(abs(signed),95)),fraction_within_5mm=float(np.mean(abs(signed)<.005)),median_depth_scale_ratio=float(np.median(ratio)))

def board_view(im,raw,scale,RGB,depth,factory,policy):
 K,D=camera(RGB);board=cv2.aruco.CharucoBoard((11,8),.021,.015,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100),np.arange(50,94,dtype=np.int32));board.setLegacyPattern(True)
 ch,ids,mc,mi=cv2.aruco.CharucoDetector(board).detectBoard(im)
 if ids is None or len(ids)<policy['minimum_charuco_corners']or board.checkCharucoCornersCollinear(ids):raise ValueError('board insufficient')
 obj,img=board.matchImagePoints(ch,ids);ok,rs,ts,ee=cv2.solvePnPGeneric(obj,img,K,D,flags=cv2.SOLVEPNP_IPPE);solutions=[]
 for rv,tv in zip(rs,ts):
  R=cv2.Rodrigues(rv)[0];t=tv.reshape(3)
  if np.min(obj.reshape(-1,3)@R[2]+t[2])<=0:continue
  error=cv2.projectPoints(obj,rv,t,K,D)[0].reshape(-1,2)-img.reshape(-1,2);solutions.append((float(np.sqrt(np.mean(np.sum(error*error,axis=1)))),R,t,rv))
 solutions.sort(key=lambda x:x[0])
 if not solutions or solutions[0][0]>policy['maximum_PnP_RMS_px']or len(solutions)>1 and solutions[1][0]-solutions[0][0]<policy['minimum_pose_candidate_gap_px']:raise ValueError('poor or ambiguous board pose')
 rms,R,t,rv=solutions[0];Td=np.array(factory['forward']['R']);dt=np.array(factory['forward']['t_mm'])/1000
 pts=native_points(raw,scale,depth)@Td.T+dt;pts=pts[np.isfinite(pts).all(1)&(pts[:,2]>.05)]
 uv=cv2.projectPoints(pts,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
 outline=np.array([[.010,.010,0],[.221,.010,0],[.221,.158,0],[.010,.158,0]])
 poly=cv2.projectPoints(outline,rv,t,K,D)[0].reshape(-1,2);mask=np.zeros(im.shape[:2],np.uint8);cv2.fillConvexPoly(mask,np.rint(poly).astype(np.int32),1)
 pix=np.rint(uv).astype(int);inside=(pix[:,0]>=0)&(pix[:,0]<im.shape[1])&(pix[:,1]>=0)&(pix[:,1]<im.shape[0]);selected=np.zeros(len(pix),bool);selected[inside]=mask[pix[inside,1],pix[inside,0]]>0;points=pts[selected]
 if len(points)<policy['minimum_board_depth_points']:raise ValueError('insufficient depth inside projected board')
 metric=point_stats(points,R,t);n,d,inliers=fit_plane(points)
 if n@R[:,2]<0:n=-n;d=-d
 angle=float(np.degrees(np.arccos(np.clip(n@R[:,2],-1,1))))
 rr=rays(ch.reshape(-1,2),RGB);zz=-d/(rr@n);corners=rr*zz[:,None];lookup={int(k):v for k,v in zip(ids.ravel(),corners)};lengths=[]
 for k,p in lookup.items():
  for nxt in [k+1 if k%10<9 else -1,k+10 if k//10<6 else -1]:
   if nxt in lookup:lengths.append(float(np.linalg.norm(p-lookup[nxt])))
 passed=(metric['median_absolute_error_m']<=policy['maximum_median_absolute_plane_error_m']and metric['P95_absolute_error_m']<=policy['maximum_P95_absolute_plane_error_m']and metric['fraction_within_5mm']>=policy['minimum_fraction_within_5mm']and policy['median_depth_scale_ratio_bounds'][0]<=metric['median_depth_scale_ratio']<=policy['median_depth_scale_ratio_bounds'][1]and angle<=policy['maximum_depth_vs_PnP_plane_normal_angle_deg'])
 T=np.eye(4);T[:3,:3]=R;T[:3,3]=t
 result=dict(passed=bool(passed),charuco_corners=len(ids),RGB_reprojection_RMS_px=rms,depth_vs_RGB_plane=metric,depth_plane_normal_RGB=n.tolist(),depth_plane_offset_m=float(d),depth_plane_inlier_fraction=inliers,depth_vs_PnP_normal_angle_deg=angle,depth_plane_corner_square_lengths_m=dict(n=len(lengths),median=float(np.median(lengths)),P95_absolute_error=float(np.percentile(abs(np.array(lengths)-.021),95))),T_RGB_from_board=T.tolist(),selection='project depth into fixed board interior, no PnP residual filtering; primary metrics include all selected depth points')
 ann=im.copy();cv2.aruco.drawDetectedCornersCharuco(ann,ch,ids);cv2.polylines(ann,[np.rint(poly).astype(np.int32)],True,(0,255,255),2);cv2.drawFrameAxes(ann,K,D,rv,t,.04)
 text='Board: %d corners, RGB %.3f px, depth median %.2f mm'%(len(ids),rms,metric['median_absolute_error_m']*1000);cv2.putText(ann,text,(15,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
 return result,ann
