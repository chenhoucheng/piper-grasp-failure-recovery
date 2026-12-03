"""Continuous native-physics backend and camera bridge for the open-table task.

Only this backend owns private state. Fault schedules and overview pictures do
not enter Actor/task. No welds, teleports, state restoration, or object resets
occur after initialization. Faults are controlled actuator faults, not claims
of naturally occurring frictional slip.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
if sys.platform=='win32':sys.path.insert(0,str(ROOT/'.work_week1/mujoco340_local'))
else:os.environ.setdefault('MUJOCO_GL','egl')
import mujoco
import numpy as np
from PIL import Image

from simulation.open_tabletop.actor import Actor,task
from simulation.sensor_only.contract import SCHEMA,decode,save_packet
from simulation.sensor_only.reference_servo import QPositionPI
from simulation.open_tabletop.model_io import load_model

REPORT=ROOT/'simulation/training_results'/os.environ.get('OPEN_TABLETOP_REPORT','gemini2_open_tabletop_v1_20261114')
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))


class Bridge:
    def __init__(self,case,label):
        self.info=read(REPORT/'scene_preflight.json');self.root=Path(self.info['root'])
        self.output=self.root/label;self.output.mkdir(exist_ok=False)
        (self.output/'packets').mkdir();(self.output/'overview').mkdir()
        self.model=load_model(self.root/'scene.mjb');self.data=mujoco.MjData(self.model)
        with np.load(self.root/'initial.npz') as z:self.data.qpos[:]=z['qpos'];self.data.ctrl[:]=z['ctrl']
        self.reference=np.degrees(self.data.qpos[:6]).copy();self.servo=QPositionPI()
        self.cal=read(REPORT/'calibration.json');self.calhash=hashlib.sha256((REPORT/'calibration.json').read_bytes()).hexdigest()
        self.session=str(uuid4());self.seq=0;self.case=case;self.attempt=0;self.phase='initial';self.steps=0
        self.command=.035;self.trace=[];self.observations=[];self.faults=[];self.transport_start=None
        self.computations=[];self.actions=[]
        (self.output/'source').mkdir()
        for name in ('run.py','actor.py','prepare.py'):
            (self.output/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        self.renderer=mujoco.Renderer(self.model,height=720,width=1280)
        self.option=mujoco.MjvOption();self.option.sitegroup[:]=0;self.option.geomgroup[:]=[1,1,1,0,0,0]
        self.last_capture=-1.;self.callback=None;self.max_error=0.;self.monitor_stop=False
        mujoco.mj_forward(self.model,self.data)

    def next_attempt(self):self.attempt+=1

    def compute(self,function,monitor=None):
        start=time.perf_counter_ns();result=function();elapsed=time.perf_counter_ns()-start
        self.computations.append(dict(start_step=self.steps,wall_ns=elapsed,phase=self.phase))
        self.wait(elapsed/1e9,self.phase,monitor)
        return result

    def integrate(self):
        """One default native step; specialized backends may refine integration."""
        mujoco.mj_step(self.model,self.data)

    def persist_packet(self,path,packet):
        save_packet(path,packet)

    def step(self):
        q=np.degrees(self.data.qpos[:6]);error=float(max(abs(q-self.reference)));self.max_error=max(error,self.max_error)
        if not np.isfinite(self.data.qpos).all() or error>3.:raise RuntimeError('SIMULATION_TRACKING_BOUND')
        self.data.ctrl[:6]=np.radians(self.servo.update(self.reference,q,.002)[0])
        actual=self.command
        if self.case=='empty' and self.attempt==0 and self.phase in ('close','prelift','test_lift','verify_lift'):
            actual=max(actual,.030)
            if not any(x['kind']=='ACTUATOR_CLOSURE_SATURATION' for x in self.faults):
                self.faults.append(dict(kind='ACTUATOR_CLOSURE_SATURATION',time_s=self.steps*.002))
        if self.case=='drop' and self.attempt==0 and self.phase=='transport':
            if self.transport_start is None:self.transport_start=self.steps*.002
            elapsed=self.steps*.002-self.transport_start
            if 1.0<=elapsed<1.9:
                actual=.035
                if not any(x['kind']=='TRANSIENT_GRIPPER_OPEN_FAULT' for x in self.faults):
                    self.faults.append(dict(kind='TRANSIENT_GRIPPER_OPEN_FAULT',time_s=self.steps*.002))
        self.data.ctrl[6]=actual
        self.integrate();self.steps+=1
        if self.steps%20==0:
            pairs=[]
            for c in self.data.contact[:self.data.ncon]:
                if c.exclude or c.efc_address<0:continue
                pairs.append([self.model.geom(c.geom1).name or str(c.geom1),self.model.geom(c.geom2).name or str(c.geom2)])
            self.trace.append(dict(t=self.steps*.002,phase=self.phase,attempt=self.attempt,
                qpos=self.data.qpos.tolist(),ctrl=self.data.ctrl.tolist(),reference_deg=self.reference.tolist(),
                commanded_gripper=self.command,contacts=pairs))

    def observe(self,phase):
        self.phase=phase;self.renderer.update_scene(self.data,camera='gemini2_rgb_calibrated',scene_option=self.option)
        rgb=self.renderer.render()[::2,::2].copy()
        self.renderer.enable_depth_rendering();depth=self.renderer.render()[::2,::2].copy();self.renderer.disable_depth_rendering()
        lo,hi=self.cal['depth_working_range_m'];depth[(depth<lo)|(depth>hi)|~np.isfinite(depth)]=np.nan
        stamp=round(self.steps*.002*1e9)
        meta=dict(schema=SCHEMA,session_id=self.session,frame_id=str(uuid4()),sequence=self.seq,
                  rgb_time_ns=stamp,depth_time_ns=stamp,joint_time_ns=stamp,received_time_ns=stamp,
                  calibration_sha256=self.calhash)
        packet=decode(meta,rgb,depth,np.degrees(self.data.qpos[:6]),self.cal,self.calhash)
        self.persist_packet(self.output/'packets'/f'{self.seq:05d}.npz',packet)
        self.renderer.update_scene(self.data,camera='overview',scene_option=self.option)
        Image.fromarray(self.renderer.render()[::2,::2]).save(self.output/'overview'/f'{self.seq:05d}.jpg',quality=88)
        self.observations.append(dict(time_s=self.steps*.002,frame_id=meta['frame_id'],sequence=self.seq,phase=phase,attempt=self.attempt))
        self.seq+=1;self.last_capture=self.steps*.002
        # Declared acquisition/decision transport, continuous physics while held.
        for _ in range(11):self.step()
        return packet

    def tick(self,callback):
        if self.steps*.002-self.last_capture>=.10:
            packet=self.observe(self.phase)
            if callback:
                start=time.perf_counter_ns();stop=callback(packet);elapsed=time.perf_counter_ns()-start
                self.computations.append(dict(start_step=self.steps,wall_ns=elapsed,phase=self.phase,kind='rgb_monitor'))
                for _ in range(int(np.ceil(elapsed/2_000_000))):self.step()
                if stop:
                    self.actions.append(dict(kind='FREEZE_REFERENCE',time_s=self.steps*.002,phase=self.phase,
                        source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],reference_deg=self.reference.tolist()))
                    self.monitor_stop=True;return True
        return False

    def wait(self,seconds,phase,monitor):
        self.phase=phase;end=self.steps+int(np.ceil(seconds/.002));self.monitor_stop=False
        while self.steps<end:
            if self.tick(monitor):return True
            self.step()
        return False

    def grip(self,command,seconds,phase,monitor):
        self.actions.append(dict(kind='GRIPPER_COMMAND',time_s=self.steps*.002,phase=phase,command_m=command))
        self.command=command
        return self.wait(seconds,phase,monitor)

    def move(self,goal,phase,monitor):
        self.phase=phase;start=self.reference.copy();goal=np.asarray(goal)
        duration=max(.1,float(max(abs(goal-start)))/4.);begin=self.steps;end=begin+round((duration+4.)/.002)
        self.monitor_stop=False;settled=0
        self.actions.append(dict(kind='JOINT_PATH_START',time_s=self.steps*.002,phase=phase,goal_deg=goal.tolist()))
        while self.steps<end:
            elapsed=(self.steps-begin)*.002;alpha=min(1.,elapsed/duration)
            self.reference=start+(goal-start)*alpha
            if self.tick(monitor):
                return True
            self.step()
            if alpha==1 and max(abs(np.degrees(self.data.qpos[:6])-goal))<.10:
                settled+=1
                if settled>=100:return False
            else:settled=0
        raise RuntimeError('SIMULATION_SEGMENT_DID_NOT_SETTLE_'+phase)

    def finish(self,result,actor):
        self.renderer.close()
        trace=self.output/'private_physics_trace.json.gz'
        with gzip.open(trace,'wt',encoding='utf8') as f:json.dump(self.trace,f,separators=(',',':'))
        final=self.data.qpos[8:11].copy();peak=max((x['qpos'][10] for x in self.trace),default=float(final[2]))
        # Evaluation only, after the actor has finished; not fed back as success.
        evaluator=dict(center_m=final.tolist(),center_in_goal=bool(abs(final[0]-.28)<.035 and abs(final[1]-.13)<.025),
                       final_center_height_m=float(final[2]),peak_center_height_m=float(peak))
        report=dict(label=self.output.name,case=self.case,outcome=result,attempts=self.attempt+1,
                    duration_s=self.steps*.002,physics_steps=self.steps,packets=self.seq,max_q_reference_error_deg=self.max_error,
                    input_only=['wrist_RGB','wrist_depth','measured_q6'],calibration_sha256=self.calhash,
                    original_fingers=True,box_walls=0,carrier=0,object_resets_after_initialization=0,
                    private_faults=self.faults,offline_evaluation=evaluator,events=actor.events,
                    observations=self.observations,computations=self.computations,actions=self.actions,trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                    raw_directory=str(self.output),hardware_commands=0,development_only=True,
                    compute_timing='22 ms acquisition service; actor localization/IK wall time charged as held-reference physics; rendering/archive offline; no real-device timing claim',
                    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.output/'source').iterdir()})
        dest=REPORT/self.output.name;dest.mkdir(exist_ok=False)
        (dest/'result.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(json.dumps({k:v for k,v in report.items() if k not in ('events','observations','computations','actions')}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('case',choices=['normal','empty','drop']);p.add_argument('--label',required=True);a=p.parse_args()
    bridge=Bridge(a.case,a.label);actor=Actor(bridge.cal);outcome=None
    try:outcome=task(bridge,actor)
    except BaseException as e:
        outcome=type(e).__name__+': '+str(e)
        import traceback;traceback.print_exc()
    finally:bridge.finish(outcome,actor)

if __name__=='__main__':main()
