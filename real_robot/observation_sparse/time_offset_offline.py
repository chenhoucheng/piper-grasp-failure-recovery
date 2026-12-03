"""Offline effective camera/CAN time offset with fixed hand-eye calibration.

Convention: q_CAN_receipt(t_camera_SDK_global + delta). The estimate includes
unseparated clock/exposure/encoder/transport effects. No device or control API.
The fixed-hand-eye model is a first-stage candidate, not joint spatial calibration.
"""
from dataclasses import dataclass,asdict
import numpy as np

@dataclass(frozen=True)
class OffsetPolicy:
    minimum_s: float = -.2
    maximum_s: float = .2
    grid_step_s: float = .002
    max_joint_gap_s: float = .010
    minimum_common_frames: int = 60
    minimum_joint_range_deg: float = .5
    translation_weight_m: float = .002
    rotation_weight_deg: float = .2
    huber_norm: float = 3.
    flat_loss_range: float = 1e-5

def rot_x(a):
    c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]],float)
def rot_z(a):
    c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]],float)
def rigid(R=None,p=None):
    T=np.eye(4)
    if R is not None:T[:3,:3]=R
    if p is not None:T[:3,3]=p
    return T
def inverse(T):
    x=np.broadcast_to(np.eye(4),np.shape(T)).copy();x[...,:3,:3]=np.swapaxes(T[...,:3,:3],-1,-2)
    x[...,:3,3]=-np.einsum('...ij,...j->...i',x[...,:3,:3],T[...,:3,3]);return x
def fk_sdk_dh0(q_deg):
    """Batched MDH0 from the archived, validated Piper FK reference (metres)."""
    q=np.asarray(q_deg,float);out=np.broadcast_to(np.eye(4),q.shape[:-1]+(4,4)).copy()
    a=[0,0,.28503,-.02198,0,0];alpha=[0,-np.pi/2,0,np.pi/2,-np.pi/2,np.pi/2]
    d=[.123,0,0,.25075,0,.091];theta=np.radians([0,-174.22,-100.78,0,0,0])
    for k in range(6):
        origin=rigid(p=[a[k],0,0])@rigid(rot_x(alpha[k]))@rigid(p=[0,0,d[k]])
        angle=np.radians(q[...,k])+theta[k];rr=np.broadcast_to(np.eye(4),out.shape).copy()
        rr[...,0,0]=np.cos(angle);rr[...,0,1]=-np.sin(angle);rr[...,1,0]=np.sin(angle);rr[...,1,1]=np.cos(angle)
        out=out@origin@rr
    return out

class JointSeries:
    """Per-joint kernel receive times. Duplicate/reversed samples are reported."""
    def __init__(self,times_ns,q_deg,epoch):
        times=np.asarray(times_ns,np.int64);q=np.asarray(q_deg,float)
        if times.ndim==1:times=np.repeat(times[:,None],6,axis=1)
        if times.shape!=q.shape or q.ndim!=2 or q.shape[1]!=6 or len(q)<3:raise ValueError('expected Mx6 joint series')
        if not np.isfinite(q).all():raise ValueError('nonfinite joint input')
        self.origin_ns=int(times.min());self.epoch=str(epoch);self.times=[];self.values=[];self.rejected=[]
        for k in range(6):
            keep=[];last=None
            for i,t in enumerate(times[:,k]):
                if last is None or t>last:keep.append(i);last=t
            self.rejected.append(len(q)-len(keep))
            self.times.append((times[keep,k]-self.origin_ns)/1e9);self.values.append(q[keep,k])
    def motion_range_deg(self):return [float(np.ptp(x)) for x in self.values]
    def interpolate(self,t_relative_s):
        t=np.asarray(t_relative_s,float)
        if any(t.min()<s[0] or t.max()>s[-1] for s in self.times):raise ValueError('joint extrapolation forbidden')
        return np.column_stack([np.interp(t,s,v) for s,v in zip(self.times,self.values)])
    def common_support(self,t,policy):
        lo=t+policy.minimum_s;hi=t+policy.maximum_s;keep=np.ones(len(t),bool)
        for s in self.times:
            keep &= (lo>=s[0])&(hi<=s[-1])
            for index in np.flatnonzero(np.diff(s)>policy.max_joint_gap_s):
                keep &= ~((hi>s[index])&(lo<s[index+1]))
        return keep

def rotation_error_deg(R,Y):
    trace=np.einsum('nij,ij->n',R,Y)
    return np.degrees(np.arccos(np.clip((trace-1)/2,-1,1)))
def mean_board_pose(poses,policy):
    trans=poses[:,:3,3];rots=poses[:,:3,:3];weights=np.ones(len(poses));center=np.median(trans,axis=0)
    for _ in range(4):
        U,s,V=np.linalg.svd(np.average(rots,axis=0,weights=weights));meanR=U@np.diag([1,1,np.linalg.det(U@V)])@V
        angle=rotation_error_deg(rots,meanR);norm=np.hypot(np.linalg.norm(trans-center,axis=1)/policy.translation_weight_m,angle/policy.rotation_weight_deg)
        weights=np.minimum(1,policy.huber_norm/np.maximum(norm,1e-12));center=np.average(trans,axis=0,weights=weights)
    return rigid(meanR,center)
def residual_summary(poses,Y,policy):
    distance=np.linalg.norm(poses[:,:3,3]-Y[:3,3],axis=1);angle=rotation_error_deg(poses[:,:3,:3],Y[:3,:3])
    z=np.hypot(distance/policy.translation_weight_m,angle/policy.rotation_weight_deg);h=policy.huber_norm
    loss=np.where(z<=h,.5*z*z,h*(z-.5*h))
    return dict(robust_loss=float(np.mean(loss)),translation_RMS_m=float(np.sqrt(np.mean(distance**2))),
        translation_median_m=float(np.median(distance)),translation_P95_m=float(np.percentile(distance,95)),
        rotation_RMS_deg=float(np.sqrt(np.mean(angle**2))),rotation_P95_deg=float(np.percentile(angle,95)),frames=len(poses))

class OffsetProblem:
    def __init__(self,joints,camera_times_ns,T_camera_from_board,X_flange_from_camera,epoch,policy=None,frame_ids=None):
        self.policy=policy or OffsetPolicy();self.joints=joints
        if str(epoch)!=joints.epoch:raise ValueError('cross-epoch calibration forbidden')
        tt=np.asarray(camera_times_ns,np.int64);poses=np.asarray(T_camera_from_board,float);self.X=np.asarray(X_flange_from_camera,float)
        if tt.ndim!=1 or poses.shape!=(len(tt),4,4) or len(tt)<2:raise ValueError('invalid camera pose input')
        if np.any(np.diff(tt)<=0):raise ValueError('camera timestamps must strictly increase')
        if not np.isfinite(poses).all() or not np.isfinite(self.X).all():raise ValueError('nonfinite camera calibration')
        for mats in [poses,self.X[None]]:
            if not np.allclose(mats[:,3,:],[0,0,0,1],atol=1e-8):raise ValueError('bad rigid-transform last row')
            if not np.allclose(np.swapaxes(mats[:,:3,:3],1,2)@mats[:,:3,:3],np.eye(3),atol=1e-5) or np.any(np.linalg.det(mats[:,:3,:3])<.99):raise ValueError('bad rotation')
        relative=(tt-joints.origin_ns)/1e9;self.keep=joints.common_support(relative,self.policy)
        self.t=relative[self.keep];self.visual=poses[self.keep];self.source_ids=np.asarray(frame_ids if frame_ids is not None else np.arange(len(tt)))[self.keep].tolist()
        self.input_frames=len(tt)
    def board_poses(self,delta_s):return fk_sdk_dh0(self.joints.interpolate(self.t+delta_s))@self.X@self.visual
    def evaluate(self,delta_s,fixed_board=None):
        poses=self.board_poses(delta_s);Y=mean_board_pose(poses,self.policy) if fixed_board is None else np.asarray(fixed_board,float)
        out=residual_summary(poses,Y,self.policy);out['T_base_from_board']=Y.tolist();return out
    def solve(self):
        p=self.policy;out=dict(status='NOT_ESTIMATED',physical_sync_verified=False,motion_admitted=False,
            parameter='effective_delta_s: q_CAN_receipt(t_camera_SDK_global + delta)',handeye_fixed=True,
            policy=asdict(p),input_frames=self.input_frames,common_frames=len(self.t),common_frame_ids=self.source_ids,
            joint_motion_range_deg=self.joints.motion_range_deg(),joint_samples_rejected_per_axis=self.joints.rejected)
        if max(out['joint_motion_range_deg'])<p.minimum_joint_range_deg:
            out['status']='UNOBSERVABLE_STATIC';return out
        if len(self.t)<p.minimum_common_frames:out['status']='INSUFFICIENT_COMMON_SUPPORT';return out
        grid=np.linspace(p.minimum_s,p.maximum_s,round((p.maximum_s-p.minimum_s)/p.grid_step_s)+1)
        losses=[self.evaluate(float(d))['robust_loss'] for d in grid];out['profile']=[dict(delta_s=float(d),loss=l) for d,l in zip(grid,losses)]
        span=max(losses)-min(losses)
        if span<p.flat_loss_range:out['status']='UNOBSERVABLE_FLAT_PROFILE';return out
        k=int(np.argmin(losses))
        if k in (0,len(grid)-1):out['status']='SEARCH_BOUNDARY_MINIMUM';return out
        a,b=float(grid[k-1]),float(grid[k+1]);phi=(np.sqrt(5)-1)/2;c=b-phi*(b-a);d=a+phi*(b-a)
        fc=self.evaluate(c)['robust_loss'];fd=self.evaluate(d)['robust_loss']
        for _ in range(24):
            if fc<fd:b,d,fd=d,c,fc;c=b-phi*(b-a);fc=self.evaluate(c)['robust_loss']
            else:a,c,fc=c,d,fd;d=a+phi*(b-a);fd=self.evaluate(d)['robust_loss']
        delta=(a+b)/2;fit=self.evaluate(delta);local=[i for i in range(1,len(grid)-1) if losses[i]<=losses[i-1] and losses[i]<losses[i+1]]
        competitors=[float(grid[i]) for i in local if abs(grid[i]-delta)>.020 and losses[i]<=fit['robust_loss']+max(1e-5,.01*span)]
        out.update(status='MULTIMODAL_PROFILE' if competitors else 'CANDIDATE_REQUIRES_HELDOUT',effective_delta_s=delta,
            fit=fit,zero_offset=self.evaluate(0.),competing_minima_s=competitors,
            numerical_search_resolution_is_not_time_accuracy=True,absolute_time_uncertainty_estimated=False)
        return out

def validate_heldout(problem,candidate):
    if candidate.get('status')!='CANDIDATE_REQUIRES_HELDOUT':raise ValueError('no eligible candidate')
    if len(problem.t)<problem.policy.minimum_common_frames:raise ValueError('insufficient heldout common support')
    Y=candidate['fit']['T_base_from_board'];delta=candidate['effective_delta_s']
    return dict(status='VALIDATION_REPORT_ONLY_TASK_LIMITS_REQUIRED',calibration_refitted=False,board_refitted=False,handeye_refitted=False,
        compensated=problem.evaluate(delta,Y),uncompensated=problem.evaluate(0.,Y),physical_sync_verified=False,motion_admitted=False)

def diagnose_segments(problem,segments=3,maximum_spread_s=.005):
    """Descriptive consistency check; not a confidence interval or safety bound."""
    rows=[]
    for ii in np.array_split(np.arange(len(problem.t)),segments):
        if not len(ii):continue
        absolute=problem.joints.origin_ns+np.rint(problem.t[ii]*1e9).astype(np.int64)
        sub=OffsetProblem(problem.joints,absolute,problem.visual[ii],problem.X,problem.joints.epoch,
                          problem.policy,frame_ids=np.array(problem.source_ids)[ii])
        fit=sub.solve();rows.append(dict(common_frames=fit['common_frames'],status=fit['status'],effective_delta_s=fit.get('effective_delta_s')))
    good=[x['effective_delta_s'] for x in rows if x['status']=='CANDIDATE_REQUIRES_HELDOUT']
    spread=max(good)-min(good) if len(good)==segments else None
    status='INSUFFICIENT_SEGMENT_IDENTIFIABILITY' if spread is None else ('CONSTANT_OFFSET_MODEL_REJECTED' if spread>maximum_spread_s else 'SEGMENT_DIAGNOSTIC_PASS_ONLY')
    return dict(status=status,segments=rows,descriptive_spread_s=spread,diagnostic_threshold_s=maximum_spread_s,
                physical_sync_verified=False,motion_admitted=False,confidence_interval=False)
