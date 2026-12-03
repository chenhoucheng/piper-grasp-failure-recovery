"""Q-only reference governor and bounded outer position correction."""
import numpy as np
from .contract import ObservationError

def six(value):
    q=np.asarray(value,float)
    if q.shape!=(6,) or not np.isfinite(q).all():raise ObservationError('six finite reference/measured angles required')
    return q

class JointReferenceGovernor:
    def __init__(self,start,goal,rate_deg_s=.1,advance_error_deg=.015,step_limit_deg=.02):
        self.start=six(start).copy();self.goal=six(goal).copy();self.reference=self.start.copy();self.progress=0.
        self.rate=rate_deg_s;self.error_limit=advance_error_deg;self.step_limit=step_limit_deg
        if not 0<self.rate<=.2 or not 0<self.error_limit<.05 or not 0<self.step_limit<=.02:raise ObservationError('invalid conservative governor bounds')
    def update(self,measured,dt_s):
        q=six(measured)
        if not np.isfinite(dt_s) or not 0<dt_s<=.15:raise ObservationError('governor update interval invalid')
        error=float(np.max(abs(q-self.reference)));advanced=False;distance=float(np.max(abs(self.goal-self.start)))
        if error<=self.error_limit and distance>0 and self.progress<1:
            increment=min(self.rate*dt_s,self.step_limit)/distance;self.progress=min(1.,self.progress+increment)
            self.reference=self.start+(self.goal-self.start)*self.progress;advanced=True
        return self.reference.copy(),dict(progress=self.progress,advanced=advanced,measured_reference_error_deg=error)

def bounded_position_correction(reference,measured,gain=4.,limit_deg=.25):
    ref=six(reference);q=six(measured)
    if gain!=4. or limit_deg!=.25:raise ObservationError('correction differs from frozen development configuration')
    correction=np.clip(gain*(ref-q),-limit_deg,limit_deg)
    return ref+correction,correction

class QPositionPI:
    """Bounded compensation for external load, measured q only."""
    def __init__(self):self.bias=np.zeros(6)
    def update(self,reference,measured,dt_s):
        ref=six(reference);q=six(measured)
        if not np.isfinite(dt_s) or not 0<dt_s<=.01:raise ObservationError('PI feedback interval invalid')
        error=ref-q;self.bias=np.clip(self.bias+2.*error*dt_s,-.25,.25)
        correction=np.clip(4.*error+self.bias,-.25,.25)
        return ref+correction,correction.copy()
