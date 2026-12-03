"""Static hold only. No reset, motor lifecycle, gripper, or trajectory interface."""
import math,struct
from dataclasses import dataclass
LIMITS=((-150.,150.),(0.,180.),(-170.,0.),(-100.,100.),(-70.,70.),(-120.,120.))
PERMITTED=frozenset((0x151,0x155,0x156,0x157))
def legal(q):return len(q)==6 and all(math.isfinite(x) and lo<=x<=hi for x,(lo,hi) in zip(q,LIMITS))
def encode_hold(q,speed_percent=10):
 if not legal(q):raise ValueError('feedback outside limits; never clamp it into a hold target')
 if speed_percent not in (1,5,10):raise ValueError('speed percentage outside this service capability')
 frames=[(0x151,bytes((1,1,speed_percent,0,0,0,0,0)))]
 frames += [(cid,b''.join(round(x*1000).to_bytes(4,'big',signed=True) for x in q[i*2:i*2+2])) for i,cid in enumerate((0x155,0x156,0x157))]
 return tuple(frames)
def pack_frames(frames):
 if any(cid not in PERMITTED or len(data)!=8 for cid,data in frames):raise ValueError('frame denied at transport boundary')
 return b''.join(struct.pack('=IB3x8s',cid,8,data) for cid,data in frames)
@dataclass(frozen=True)
class Snapshot:
 q:tuple
 joint_age:float
 status_age:float
 motor_age:float
 enabled:tuple
 ctrl_mode:int
 move_mode:int
 arm_status:int
 err_code:int
 motor_faults:tuple=()
 pair_spread:float=0.
 def hardware_healthy(self):return (len(self.q)==6 and all(math.isfinite(x) and abs(x)<=360 for x in self.q) and max(self.joint_age,self.status_age,self.motor_age)<.2 and self.pair_spread<.02 and len(self.enabled)==6 and all(self.enabled) and not any(self.motor_faults) and self.ctrl_mode==1 and self.move_mode==1 and self.arm_status==0 and self.err_code==0)
 def healthy(self):return legal(self.q) and self.hardware_healthy()
class Decoder:
 def __init__(self):self.joints={};self.motors={};self.status=None;self.status_time=None;self.external_lifecycle=False
 def feed(self,b,now):
  if len(b)!=16:return
  cid,dlc,data=struct.unpack('=IB3x8s',b)
  if cid&0xe0000000 or dlc!=8:return
  if cid in (0x2a5,0x2a6,0x2a7):self.joints[cid]=(now,(int.from_bytes(data[:4],'big',signed=True)/1000.,int.from_bytes(data[4:],'big',signed=True)/1000.))
  elif cid==0x2a1:self.status=data;self.status_time=now
  elif 0x261<=cid<=0x266:self.motors[cid]=(now,data[5])
  elif cid in (0x150,0x151,0x155,0x156,0x157,0x159,0x471):self.external_lifecycle=True
 def snapshot(self,now):
  if len(self.joints)!=3 or len(self.motors)!=6 or self.status is None:return None
  js=[self.joints[k] for k in (0x2a5,0x2a6,0x2a7)];ms=[self.motors[k] for k in range(0x261,0x267)];q=tuple(v for _,pair in js for v in pair);s=self.status
  return Snapshot(q,now-min(x[0] for x in js),now-self.status_time,now-min(x[0] for x in ms),tuple(bool(x[1]&64) for x in ms),s[0],s[2],s[1],int.from_bytes(s[6:8],'big'),tuple(x[1]&0xbf for x in ms),max(x[0] for x in js)-min(x[0] for x in js))
class StaticHold:
 def __init__(self):self.state='BOOT_READ_ONLY';self.reference=None;self.frames=();self.reason='';self.cycles=0;self.fault_latched=False
 def boot(self,snapshot,stable_ranges,external=False,reference=None,speed_percent=10):
  if snapshot is None or not snapshot.healthy() or max(stable_ranges,default=999)>.1 or external:
   raise ValueError('requires legal, fresh, stable, already-enabled CAN MOVJ position hold; no automatic startup/reset allowed')
  reference=tuple(snapshot.q) if reference is None else tuple(reference)
  if not legal(reference) or max(abs(x-y) for x,y in zip(reference,snapshot.q))>.3:raise ValueError('hold reference is not the established current pose')
  self.reference=reference;self.frames=encode_hold(self.reference,speed_percent);self.state='HOLD_ENABLED';return self.frames
 def pause(self,reason):
  if not self.fault_latched:self.state='PAUSED_HOLD';self.reason=reason
 def cycle(self,snapshot,soft_reason=None,external=False):
  if self.reference is None:raise ValueError('boot gate not passed')
  if self.fault_latched:return ()
  if external or snapshot is None or not snapshot.hardware_healthy():
   self.state='HARDWARE_FAULT_OBSERVE';self.reason='external_control_or_hardware_status';self.fault_latched=True;return ()
  if soft_reason:self.pause(soft_reason)
  if max(abs(x-y) for x,y in zip(snapshot.q,self.reference))>1.:self.pause('tracking_deviation')
  self.cycles+=1;return self.frames
 def info(self):return dict(state=self.state,reason=self.reason,reference_joint_deg=self.reference,hold_cycles=self.cycles,fault_latched=self.fault_latched,hold_core_lifecycle_capability=False,position_target_updates_allowed=False,physical_hold_guaranteed=False)
