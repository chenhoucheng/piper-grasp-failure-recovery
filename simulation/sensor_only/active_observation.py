"""Camera/q-only observation endpoint proposals, never hardware commands.

Uses a partial RGB-D surface point only to frame a new observation. It must
not be used as a grasp target. Endpoint IK does not admit a collision-free
trajectory; scene and robot safety checks must precede future execution.
"""
import numpy as np
from .perception import inspect, camera_pose

# Fixed manufacturer-model joint limits, not dynamic scene information.
LOW = np.array([-2.618,0,-2.697,-1.832,-1.22,-3.14]) + np.radians(.05)
HIGH = np.array([2.618,3.14,0,1.832,1.22,3.14]) - np.radians(.05)


def rotation_vector(rotation):
    cosine = np.clip((np.trace(rotation)-1)/2,-1,1)
    angle = np.arccos(cosine)
    v = np.array([rotation[2,1]-rotation[1,2],rotation[0,2]-rotation[2,0],rotation[1,0]-rotation[0,1]])
    if angle < 1e-7:
        return v/2
    if abs(np.sin(angle)) < 1e-6:
        _, vectors = np.linalg.eigh((rotation+rotation.T)/2)
        return vectors[:,-1]*angle
    return v*angle/(2*np.sin(angle))


def look_at(eye, target, reference_right):
    z = np.asarray(target)-eye;z=z/np.linalg.norm(z)
    x = reference_right-z*np.dot(reference_right,z)
    if np.linalg.norm(x)<.05:
        x=np.cross([0,1,0],z)
    x=x/np.linalg.norm(x);y=np.cross(z,x)
    t=np.eye(4);t[:3,:3]=np.column_stack((x,y,z));t[:3,3]=eye
    return t


def inverse_camera_pose(desired, q_start_deg, calibration, iterations=110):
    q=np.clip(np.radians(q_start_deg),LOW,HIGH)
    weight=np.array([1,1,1,.12,.12,.12])
    def residual(current):
        return np.r_[desired[:3,3]-current[:3,3],rotation_vector(desired[:3,:3]@current[:3,:3].T)]*weight
    for _ in range(iterations):
        current=camera_pose(np.degrees(q),calibration);error=residual(current)
        if np.linalg.norm(error[:3])<.0008 and np.linalg.norm(error[3:])/.12<np.radians(.3):
            break
        jacobian=np.zeros((6,6));eps=1e-5
        for j in range(6):
            perturb=q.copy();perturb[j]+=eps
            pose=camera_pose(np.degrees(perturb),calibration)
            jacobian[:,j]=np.r_[(pose[:3,3]-current[:3,3])/eps,
                                       rotation_vector(pose[:3,:3]@current[:3,:3].T)/eps]*weight
        delta=np.linalg.solve(jacobian.T@jacobian+.003**2*np.eye(6),jacobian.T@error)
        delta*=min(1.,np.radians(10)/max(abs(delta).max(),1e-12))
        improved=False
        for scale in (1,.5,.2,.05):
            candidate=np.clip(q+delta*scale,LOW,HIGH)
            if np.linalg.norm(residual(camera_pose(np.degrees(candidate),calibration)))<np.linalg.norm(error):
                q=candidate;improved=True;break
        if not improved:break
    final=camera_pose(np.degrees(q),calibration)
    position_error=float(np.linalg.norm(final[:3,3]-desired[:3,3]))
    rotation_error=float(np.degrees(np.linalg.norm(rotation_vector(desired[:3,:3]@final[:3,:3].T))))
    return dict(q_goal_deg=np.degrees(q).tolist(),position_error_m=position_error,
                rotation_error_deg=rotation_error,ik_passed=position_error<.002 and rotation_error<.6)


def propose(packet, calibration):
    evidence=inspect(packet,calibration)
    if evidence['object_surface_point_base_m'] is None:
        return dict(status='NO_DEPTH_ANCHOR',q_goal_deg=None,
                    reason='Do not invent object distance from invalid depth. Held-object range cannot be repaired by moving the wrist.',
                    grasp_allowed=False,trajectory_admitted=False)
    point=np.asarray(evidence['object_surface_point_base_m'])
    initial=camera_pose(packet.q_deg,calibration)
    heading=np.degrees(np.arctan2(point[1],point[0]))
    seeds=[packet.q_deg,[heading,55,-85,0,20,0],[heading,85,-95,0,35,0]]
    candidates=[]
    # Fixed design grid around a sensor-derived point, never an object/box pose.
    for height in (.30,.36):
        for dx,dy in ((-.10,0),(0,0),(0,-.10)):
            eye=point+np.array([dx,dy,height])
            desired=look_at(eye,point,initial[:3,0])
            for seed in seeds:
                candidate=inverse_camera_pose(desired,seed,calibration)
                if candidate['ik_passed']:
                    candidate['desired_camera_pose']=desired.tolist()
                    candidate['design_eye_offset_m']=[dx,dy,height]
                    candidate['joint_distance_from_start_deg']=float(np.linalg.norm(np.array(candidate['q_goal_deg'])-packet.q_deg))
                    candidates.append(candidate)
    if not candidates:
        return dict(status='NO_IK_ENDPOINT',q_goal_deg=None,grasp_allowed=False,trajectory_admitted=False)
    chosen=min(candidates,key=lambda c:c['joint_distance_from_start_deg'])
    return dict(status='STATIC_OBSERVATION_ENDPOINT_ONLY',anchor_from='RGB_candidate_and_valid_depth_plus_q6',
                anchor_point_base_m=point.tolist(),candidates_passing_ik=len(candidates),
                candidate_count=18,grasp_allowed=False,trajectory_admitted=False,
                **chosen)
