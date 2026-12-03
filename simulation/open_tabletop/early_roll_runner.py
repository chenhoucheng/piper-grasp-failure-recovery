"""Frozen vision controller, private early torque, and per-step geometry evidence."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import mujoco
from simulation.open_tabletop.variants import VariantBridge
from simulation.open_tabletop.run import Bridge,REPORT
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.recovery_task import task


class EarlyRollBridge(VariantBridge):
    def __init__(self,spec):
        super().__init__(spec)
        self.geometry=[]
        self.corners=np.array([[x,y,z] for x in [-.024,.024] for y in [-.016,.016] for z in [-.018,.018]])
        self.block_id=self.model.body('block').id

    def step(self):
        if self.steps*.002>=450:raise RuntimeError('DECLARED_450S_SIMULATION_BUDGET')
        if self.steps%1000==0 and shutil.disk_usage(self.output).free<1200000000:raise RuntimeError('PRESERVE_RESULTS_STORAGE_BUDGET')
        if self.phase=='transport' and self.attempt==0 and self.force_start is None:self.force_start=self.steps*.002
        force=torque=0.
        if self.force_start is not None:
            t=self.steps*.002-self.force_start
            if 1.<=t<1.6:
                force=self.spec['down_force_n']
                if not any(e['kind']=='EXTERNAL_DOWNWARD_FORCE' for e in self.faults):
                    self.faults.append(dict(kind='EXTERNAL_DOWNWARD_FORCE',time_s=self.steps*.002,force_n=force,scheduled_duration_s=.6))
            if 1.<=t<1.04:
                torque=self.spec['roll_torque_nm']
                if torque and not any(e['kind']=='EXTERNAL_ROLL_TORQUE' for e in self.faults):
                    self.faults.append(dict(kind='EXTERNAL_ROLL_TORQUE',time_s=self.steps*.002,world_x_torque_nm=torque,scheduled_duration_s=.04))
        self.data.xfrc_applied[self.block_id]=[0,0,-force,torque,0,0]
        Bridge.step(self)
        if self.steps%20==0:self.trace[-1].update(private_down_force_n=force,private_roll_torque_nm=torque)
        rot=np.zeros(9);mujoco.mju_quat2Mat(rot,self.data.qpos[11:15])
        points=self.corners@rot.reshape(3,3).T+self.data.qpos[8:11]
        contacts=0
        for c in self.data.contact[:self.data.ncon]:
            if c.exclude or c.efc_address<0:continue
            a,b=int(c.geom1),int(c.geom2)
            if self.model.geom(a).name=='open_table':other=b
            elif self.model.geom(b).name=='open_table':other=a
            else:continue
            if self.model.body(int(self.model.geom_bodyid[other])).name.startswith('link'):contacts+=1
        self.geometry.append(np.r_[self.steps*.002,float(points[:,2].min()),float(np.ptp(points[:,2])),
            contacts,force,torque,self.command,self.data.ctrl[6],self.data.qpos[8:15]])

    def geometry_columns(self):
        return ['time_s','minimum_corner_z_m','vertical_span_m','robot_table_contacts','down_force_n','roll_torque_nm',
            'commanded_gripper_m','actuated_gripper_m','center_x','center_y','center_z','quat_w','quat_x','quat_y','quat_z']

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        target=self.output/'private_step_geometry.npz'
        np.savez_compressed(target,values=np.asarray(self.geometry),columns=np.array(self.geometry_columns()))
        path=REPORT/self.output.name/'result.json';r=json.loads(path.read_text(encoding='utf8'))
        r['private_step_geometry']=dict(filename=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            samples=len(self.geometry),dt_s=.002,scope='private offline physics evaluation, never controller input')
        r['physics_mode']='unchanged contact-v2 model; scheduled COM force and early world-X torque; no state resets or gripper fault'
        path.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True);args=p.parse_args();spec=json.loads(Path(args.scenario).read_text(encoding='utf8'))
    assert spec['mode']=='normal' and spec['down_force_n']==2. and spec['roll_torque_nm'] in (0.,-.012)
    assert abs(spec['dx_m'])<=.02 and abs(spec['dy_m'])<=.02 and abs(spec['yaw_deg'])<=20
    bridge=EarlyRollBridge(spec)
    for name in ['symmetric_actor.py','wrist_actor.py','recovery_actor.py','recovery_perception.py','recovery_task.py','early_roll_runner.py']:
        (bridge.output/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    actor=RecoveryActor(bridge.cal);outcome=None
    try:outcome=task(bridge,actor)
    except BaseException as e:
        outcome=type(e).__name__+': '+str(e)
        import traceback;traceback.print_exc()
    finally:bridge.finish(outcome,actor)


if __name__=='__main__':main()
