"""Supply measured current q to planning parameters, retain perception packets."""
from types import MethodType
from functools import wraps
import numpy as np

def attach_current_joint_planning(actor,feedback,journal):
    """Keep the exact frozen Actor type required by MonitorCandidate.

    Internal alternative IK search seeds in the original methods are unchanged.
    Only the methods' incoming start-q parameter is replaced by sensor feedback.
    No bridge/model/object reference is passed to these wrappers.
    """
    for name in ['plan','at_point','observation_pose']:
        original=getattr(actor,name)
        def make(original,name):
            @wraps(original)
            def call(owner,*args,**kwargs):
                sample=feedback();q=np.asarray(sample['q_deg'],dtype=float)
                if q.shape!=(6,) or not np.isfinite(q).all():raise ValueError('INVALID_CURRENT_PLANNING_Q6')
                args=list(args);index={'plan':1,'at_point':3,'observation_pose':1}[name]
                if len(args)<=index:raise ValueError('PLANNING_Q_PARAMETER_REQUIRED')
                requested=np.asarray(args[index],dtype=float).tolist();args[index]=q.copy()
                journal.append(dict(method=name,sample_id=sample['sample_id'],joint_time_ns=sample['time_ns'],
                    q_seed_parameter_deg=q.tolist(),replaced_seed_parameter_deg=requested))
                return original(*args,**kwargs)
            return call
        setattr(actor,name,MethodType(make(original,name),actor))
