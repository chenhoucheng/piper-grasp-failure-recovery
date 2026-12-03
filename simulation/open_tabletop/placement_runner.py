"""Private post-release COM-force backend; controller sees wrist RGB-D/q only."""
from pathlib import Path
import argparse
import json
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import mujoco
import numpy as np
from simulation.open_tabletop.side_start_runner import SideStartBridge
from simulation.open_tabletop.run import Bridge,REPORT
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.placement_recovery_task import task


class PlacementBridge(SideStartBridge):
    def __init__(self,spec):
        super().__init__(spec)
        self.first_placement_observation_step=None
        self.applied_placement_force=np.zeros(2)

    def step(self):
        if self.phase=='transport' and self.attempt==0 and self.first_transport_step is None:
            self.first_transport_step=self.steps
        if self.phase=='final_observation' and self.command>.02 and self.attempt==0 and self.first_placement_observation_step is None:
            self.first_placement_observation_step=self.steps
        elapsed=self.steps-self.first_transport_step if self.first_transport_step is not None else -1
        self.applied_force=self.spec['down_force_n'] if 500<=elapsed<800 else 0.
        self.applied_torque=0.
        release_elapsed=self.steps-self.first_placement_observation_step if self.first_placement_observation_step is not None else -1
        begin=self.spec['placement_force_delay_ticks'];duration=self.spec['placement_force_duration_ticks']
        magnitude=self.spec['placement_force_n'] if begin<=release_elapsed<begin+duration else 0.
        axis=np.radians(self.spec['placement_force_axis_deg'])
        self.applied_placement_force=magnitude*np.array([np.cos(axis),np.sin(axis)])
        if self.applied_force and not any(f['kind']=='EXTERNAL_DOWNWARD_FORCE' for f in self.faults):
            self.faults.append(dict(kind='EXTERNAL_DOWNWARD_FORCE',time_s=self.steps*.002,
                                   force_n=self.applied_force,scheduled_duration_s=.6))
        if magnitude and not any(f['kind']=='EXTERNAL_POST_RELEASE_LATERAL_FORCE' for f in self.faults):
            self.faults.append(dict(kind='EXTERNAL_POST_RELEASE_LATERAL_FORCE',time_s=self.steps*.002,
                force_n=magnitude,world_force_xy_n=self.applied_placement_force.tolist(),
                delay_control_ticks=begin,duration_control_ticks=duration,trigger_phase='first_final_observation_after_retreat'))
        self.data.xfrc_applied[self.block_id]=[*self.applied_placement_force,-self.applied_force,0,0,0]
        if self.steps*.002>=450:raise RuntimeError('DECLARED_450S_SIMULATION_BUDGET')
        if self.steps%1000==0 and shutil.disk_usage(self.output).free<self.storage_reserve_bytes:
            raise RuntimeError('PRESERVE_RESULTS_STORAGE_BUDGET')
        Bridge.step(self)
        if self.steps%20==0:
            self.trace[-1].update(private_down_force_n=self.applied_force,private_roll_torque_nm=0.,
                                 private_placement_force_xy_n=self.applied_placement_force.tolist())

    def integrate(self):
        for _ in range(self.substeps):
            mujoco.mj_step(self.model,self.data)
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
            self.geometry.append(np.r_[len(self.geometry)*self.model.opt.timestep+self.model.opt.timestep,
                float(points[:,2].min()),float(np.ptp(points[:,2])),contacts,self.applied_force,0.,
                self.command,self.data.ctrl[6],self.data.qpos[8:15],self.data.ctrl[:6],self.applied_placement_force])

    def geometry_columns(self):
        return super().geometry_columns()+['post_release_fx_n','post_release_fy_n']

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text(encoding='utf8'))
        r.update(controller='RecoveryActor + PlacementRecoveryTask',
                 physics_mode='unchanged fine model, continuous physics; private post-release lateral COM force and/or first-transport downward force; no state resets',
                 fault_clock=dict(control_dt_s=.002,lateral_release_delay_ticks=self.spec['placement_force_delay_ticks'],
                                  lateral_duration_ticks=self.spec['placement_force_duration_ticks'],downward_force_ticks=300 if self.spec['down_force_n'] else 0))
        p.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True)
    spec=json.loads(Path(p.parse_args().scenario).read_text(encoding='utf8'))
    assert spec['mode'] in ['normal','empty'] and spec['initial_resting_height_m']==.032
    assert spec['down_force_n'] in [0.,2.] and spec['roll_torque_nm']==0.
    assert 0<=spec['placement_force_n']<=.5 and spec['placement_force_delay_ticks']==100
    assert spec['placement_force_duration_ticks'] in [50,60,70,80,100,150,175,200]
    b=PlacementBridge(spec)
    for name in ['symmetric_actor.py','wrist_actor.py','recovery_actor.py','recovery_perception.py',
                 'recovery_task.py','active_recovery_task.py','active_table_observation.py','early_roll_runner.py',
                 'clocked_roll_runner.py','refined_recovery_runner.py','packet_archive_codec.py','model_io.py',
                 'side_start_runner.py','placement_runner.py','placement_recovery_task.py','placement_decision.py']:
        (b.output/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    actor=RecoveryActor(b.cal);outcome=None
    try:outcome=task(b,actor)
    except BaseException as exc:
        outcome=type(exc).__name__+': '+str(exc)
        import traceback;traceback.print_exc()
    finally:b.finish(outcome,actor)


if __name__=='__main__':main()
