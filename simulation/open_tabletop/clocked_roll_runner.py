"""Integer fault clock with optional 1ms integration; control cadence stays 2ms."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import mujoco
from simulation.open_tabletop.early_roll_runner import EarlyRollBridge
from simulation.open_tabletop.run import Bridge,REPORT
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.recovery_task import task


class ClockedRollBridge(EarlyRollBridge):
    def __init__(self,spec):
        super().__init__(spec)
        self.first_transport_step=None;self.applied_force=self.applied_torque=0.
        self.substeps=round(.002/self.model.opt.timestep)
        assert self.substeps in (1,2,4,8,16,32,64) and abs(self.substeps*self.model.opt.timestep-.002)<1e-12

    def step(self):
        if self.phase=='transport' and self.attempt==0 and self.first_transport_step is None:self.first_transport_step=self.steps
        elapsed=self.steps-self.first_transport_step if self.first_transport_step is not None else -1
        self.applied_force=self.spec['down_force_n'] if 500<=elapsed<800 else 0.
        self.applied_torque=self.spec['roll_torque_nm'] if 500<=elapsed<520 else 0.
        for kind,value in [('EXTERNAL_DOWNWARD_FORCE',self.applied_force),('EXTERNAL_ROLL_TORQUE',self.applied_torque)]:
            if value and not any(e['kind']==kind for e in self.faults):
                self.faults.append(dict(kind=kind,time_s=self.steps*.002,value=value,
                    **({'force_n':value,'scheduled_duration_s':.6} if kind=='EXTERNAL_DOWNWARD_FORCE' else {'world_x_torque_nm':value,'scheduled_duration_s':.04})))
        self.data.xfrc_applied[self.block_id]=[0,0,-self.applied_force,self.applied_torque,0,0]
        if self.steps*.002>=450:raise RuntimeError('DECLARED_450S_SIMULATION_BUDGET')
        if self.steps%1000==0:
            import shutil
            if shutil.disk_usage(self.output).free<getattr(self,'storage_reserve_bytes',1200000000):raise RuntimeError('PRESERVE_RESULTS_STORAGE_BUDGET')
        Bridge.step(self)
        if self.steps%20==0:self.trace[-1].update(private_down_force_n=self.applied_force,private_roll_torque_nm=self.applied_torque)

    def integrate(self):
        for _ in range(self.substeps):
            mujoco.mj_step(self.model,self.data)
            rot=np.zeros(9);mujoco.mju_quat2Mat(rot,self.data.qpos[11:15]);points=self.corners@rot.reshape(3,3).T+self.data.qpos[8:11]
            contacts=0
            for c in self.data.contact[:self.data.ncon]:
                if c.exclude or c.efc_address<0:continue
                a,b=int(c.geom1),int(c.geom2)
                if self.model.geom(a).name=='open_table':other=b
                elif self.model.geom(b).name=='open_table':other=a
                else:continue
                if self.model.body(int(self.model.geom_bodyid[other])).name.startswith('link'):contacts+=1
            self.geometry.append(np.r_[len(self.geometry)*self.model.opt.timestep+self.model.opt.timestep,
                float(points[:,2].min()),float(np.ptp(points[:,2])),contacts,self.applied_force,self.applied_torque,
                self.command,self.data.ctrl[6],self.data.qpos[8:15],self.data.ctrl[:6]])

    def geometry_columns(self):
        return super().geometry_columns()+[f'actuated_q{i}_rad' for i in range(1,7)]

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        path=REPORT/self.output.name/'result.json';r=json.loads(path.read_text(encoding='utf8'))
        r.update(control_steps=self.steps,control_timestep_s=.002,physics_steps=len(self.geometry),
            physics_timestep_s=float(self.model.opt.timestep),fault_clock='integer 2ms control steps; exactly 300 force ticks and 20 torque ticks')
        r['private_step_geometry'].update(samples=len(self.geometry),dt_s=float(self.model.opt.timestep))
        path.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True);args=p.parse_args();spec=json.loads(Path(args.scenario).read_text(encoding='utf8'))
    assert spec['mode']=='normal' and spec['down_force_n']==2. and spec['roll_torque_nm']==-.012
    bridge=ClockedRollBridge(spec)
    for name in ['symmetric_actor.py','wrist_actor.py','recovery_actor.py','recovery_perception.py','recovery_task.py','early_roll_runner.py','clocked_roll_runner.py']:
        (bridge.output/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    actor=RecoveryActor(bridge.cal);outcome=None
    try:outcome=task(bridge,actor)
    except BaseException as e:
        outcome=type(e).__name__+': '+str(e)
        import traceback;traceback.print_exc()
    finally:bridge.finish(outcome,actor)


if __name__=='__main__':main()
