"""Known cuboid resting-face initialization is private to this frozen backend."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import mujoco
from simulation.open_tabletop.refined_recovery_runner import RefinedBridge
from simulation.open_tabletop.run import REPORT
from simulation.open_tabletop.recovery_actor import RecoveryActor
from simulation.open_tabletop.active_recovery_task import task


class SideStartBridge(RefinedBridge):
    def __init__(self,spec):
        super().__init__(spec)
        height=spec['initial_resting_height_m'];assert height in (.032,.036)
        yaw=np.radians(spec['yaw_deg']/2);roll=np.pi/4 if height==.032 else 0.
        self.data.qpos[8:11]=[.30+spec['dx_m'],.275+spec['dy_m'],height/2]
        self.data.qpos[11:15]=[np.cos(yaw)*np.cos(roll),np.cos(yaw)*np.sin(roll),np.sin(yaw)*np.sin(roll),np.sin(yaw)*np.cos(roll)]
        mujoco.mj_forward(self.model,self.data)
        np.savez(self.output/'trial_initial.npz',qpos=self.data.qpos,ctrl=self.data.ctrl)
        state_spec=int(mujoco.mjtState.mjSTATE_INTEGRATION);state=np.empty(mujoco.mj_stateSize(self.model,state_spec))
        mujoco.mj_getState(self.model,self.data,state,state_spec)
        np.savez(self.output/'initial_integration_state.npz',state=state,state_spec=np.array(state_spec))

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text(encoding='utf8'));initial=self.output/'initial_integration_state.npz'
        r.update(initial_integration_state=dict(filename=initial.name,sha256=hashlib.sha256(initial.read_bytes()).hexdigest()),
            initial_face_scope='orientation/center set only before the first physics step; no later object reset',
            initial_resting_height_m=self.spec['initial_resting_height_m'])
        p.write_text(json.dumps(r,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True);args=p.parse_args();spec=json.loads(Path(args.scenario).read_text(encoding='utf8'))
    assert spec['mode'] in ('normal','empty') and spec['down_force_n']==spec['roll_torque_nm']==0.
    bridge=SideStartBridge(spec)
    for name in ['symmetric_actor.py','wrist_actor.py','recovery_actor.py','recovery_perception.py','recovery_task.py','active_recovery_task.py',
                 'active_table_observation.py','early_roll_runner.py','clocked_roll_runner.py','refined_recovery_runner.py',
                 'packet_archive_codec.py','model_io.py','side_start_runner.py']:
        (bridge.output/'source'/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    actor=RecoveryActor(bridge.cal);outcome=None
    try:outcome=task(bridge,actor)
    except BaseException as e:
        outcome=type(e).__name__+': '+str(e)
        import traceback;traceback.print_exc()
    finally:bridge.finish(outcome,actor)


if __name__=='__main__':main()
