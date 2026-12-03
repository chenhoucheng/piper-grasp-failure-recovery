"""Private camera impairment before wire encoding, preserving camera/q-only inputs."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
from uuid import uuid4
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from simulation.sensor_only.contract import SCHEMA,decode
from simulation.open_tabletop.matched_latency_runner import MatchedLatencyBridge
from simulation.open_tabletop.visibility_recovery_task import task
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.run import REPORT


class VisibilityBridge(MatchedLatencyBridge):
    def __init__(self,spec):
        super().__init__(spec)
        self.visibility_start_step=None;self.sensor_evidence=[]

    def observe(self,phase):
        self.phase=phase;self.renderer.update_scene(self.data,camera='gemini2_rgb_calibrated',scene_option=self.option)
        rgb=self.renderer.render()[::2,::2].copy()
        self.renderer.enable_depth_rendering();depth=self.renderer.render()[::2,::2].copy();self.renderer.disable_depth_rendering()
        lo,hi=self.cal['depth_working_range_m'];depth[(depth<lo)|(depth>hi)|~np.isfinite(depth)]=np.nan
        if phase=='verify_task' and self.visibility_start_step is None and self.spec['sensor_fault']!='none':
            self.visibility_start_step=self.steps
            self.faults.append(dict(kind='PRIVATE_CAMERA_STREAM_IMPAIRMENT',time_s=self.steps*.002,
                sensor_fault=self.spec['sensor_fault'],duration_ticks=self.spec['sensor_fault_ticks'],
                trigger='first explicit post-release verify_task',pixel_region='entire image; no target truth mask'))
        elapsed=self.steps-self.visibility_start_step if self.visibility_start_step is not None else -1
        impaired=0<=elapsed<self.spec['sensor_fault_ticks']
        original_rgb_hash=hashlib.sha256(rgb.tobytes()).hexdigest()
        if impaired:
            depth[:]=np.nan
            if self.spec['sensor_fault']=='occlusion':rgb[:]=80
        stamp=round(self.steps*.002*1e9)
        meta=dict(schema=SCHEMA,session_id=self.session,frame_id=str(uuid4()),sequence=self.seq,
            rgb_time_ns=stamp,depth_time_ns=stamp,joint_time_ns=stamp,received_time_ns=stamp,calibration_sha256=self.calhash)
        packet=decode(meta,rgb,depth,np.degrees(self.data.qpos[:6]),self.cal,self.calhash)
        self.persist_packet(self.output/'packets'/f'{self.seq:05d}.npz',packet)
        self.sensor_evidence.append(dict(sequence=self.seq,frame_id=meta['frame_id'],time_s=self.steps*.002,
            impaired=impaired,original_rgb_sha256=original_rgb_hash,delivered_rgb_sha256=hashlib.sha256(packet.rgb.tobytes()).hexdigest(),
            delivered_depth_sha256=hashlib.sha256(packet.depth_m.tobytes()).hexdigest(),finite_depth_pixels=int(np.isfinite(packet.depth_m).sum())))
        self.renderer.update_scene(self.data,camera='overview',scene_option=self.option)
        Image.fromarray(self.renderer.render()[::2,::2]).save(self.output/'overview'/f'{self.seq:05d}.jpg',quality=88)
        self.observations.append(dict(time_s=self.steps*.002,frame_id=meta['frame_id'],sequence=self.seq,phase=phase,attempt=self.attempt))
        self.seq+=1;self.last_capture=self.steps*.002
        for _ in range(11):self.step()
        return packet

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        p=self.output/'sensor_delivery_evidence.json.gz'
        with gzip.open(p,'wt',encoding='utf8') as f:json.dump(self.sensor_evidence,f,separators=(',',':'))
        result=REPORT/self.output.name/'result.json';r=json.loads(result.read_text(encoding='utf8'))
        r.update(controller='RecoveryActor + VisibilityRecoveryTask',sensor_delivery_evidence=dict(filename=p.name,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),packets=len(self.sensor_evidence)),
            impairment_is_private=True,visibility_scope='post-release final observation only; hold pose while gathering fresh evidence')
        result.write_text(json.dumps(r,indent=2),encoding='utf8')



class TransportVisibilityBridge(VisibilityBridge):
    def observe(self,phase):
        if (self.first_transport_step is not None and self.visibility_start_step is None
            and self.spec['sensor_fault']!='none' and self.steps-self.first_transport_step>=300):
            self.visibility_start_step=self.steps
            self.faults.append(dict(kind='PRIVATE_CAMERA_STREAM_IMPAIRMENT',time_s=self.steps*.002,
                sensor_fault=self.spec['sensor_fault'],duration_ticks=self.spec['sensor_fault_ticks'],
                trigger='first capture at least 0.6s after first transport command; continuous during pause',
                pixel_region='entire image; no target truth mask'))
        return super().observe(phase)

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text(encoding='utf8'))
        r.update(controller='TransportActor + TransportRecoveryTask',visibility_scope='airborne transport RGB/finger relation and closed-grip fresh observations')
        p.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    from simulation.open_tabletop.transport_recovery_task import task
    from simulation.open_tabletop.transport_actor import TransportActor
    from simulation.sensor_only.rgb_relative_tracking import finger_search_rois
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True)
    spec=json.loads(Path(p.parse_args().scenario).read_text(encoding='utf8'))
    assert spec['sensor_fault'] in ['none','occlusion','depth_missing']
    assert spec['sensor_fault_ticks'] in [0,1600,15000]
    assert spec['mode']=='normal' and spec['roll_torque_nm']==spec['placement_force_n']==0 and spec['down_force_n'] in [0.,2.]
    b=TransportVisibilityBridge(spec)
    for path in sorted(Path(__file__).parent.glob('*.py')):
        (b.output/'source'/path.name).write_bytes(path.read_bytes())
    known=json.loads((REPORT/'known_robot.json').read_text(encoding='utf8'))
    a=TransportActor(b.cal,finger_search_rois(b.cal,known));outcome=None
    try:outcome=task(b,a)
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:b.finish(outcome,a)


if __name__=='__main__':main()
