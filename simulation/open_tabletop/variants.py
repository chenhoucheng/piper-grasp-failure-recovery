"""Frozen-actor full tasks with startup pose variations and physical force.

Scenario data and force application exist only in this private simulation
backend. The unchanged Actor/task never receives the scenario or force signal.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from simulation.open_tabletop.run import Bridge,REPORT
from simulation.open_tabletop.actor import Actor,task
import mujoco
import numpy as np


class VariantBridge(Bridge):
    def __init__(self,spec):
        super().__init__(spec['mode'],spec['label'])
        self.spec=spec;self.force_start=None
        self.data.qpos[8:11]=[.30+spec['dx_m'],.275+spec['dy_m'],.018]
        half=np.radians(spec['yaw_deg']/2)
        self.data.qpos[11:15]=[np.cos(half),0,0,np.sin(half)]
        mujoco.mj_forward(self.model,self.data)
        np.savez(self.output/'trial_initial.npz',qpos=self.data.qpos,ctrl=self.data.ctrl)
        (self.output/'scenario.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
        (self.output/'source/variants.py').write_bytes(Path(__file__).read_bytes())

    def step(self):
        if self.steps*.002>=450:raise RuntimeError('DECLARED_450S_SIMULATION_BUDGET')
        if self.phase=='transport' and self.attempt==0 and self.force_start is None:
            self.force_start=self.steps*.002
        applied=0.
        if self.force_start is not None:
            elapsed=self.steps*.002-self.force_start
            if 1.0<=elapsed<1.6:
                applied=float(self.spec['down_force_n'])
                if applied and not any(e['kind']=='EXTERNAL_DOWNWARD_FORCE' for e in self.faults):
                    self.faults.append(dict(kind='EXTERNAL_DOWNWARD_FORCE',time_s=self.steps*.002,
                                           force_n=applied,scheduled_duration_s=.6))
        # World-coordinate wrench at the COM. No gripper-command override here.
        self.data.xfrc_applied[self.model.body('block').id,:]=[0,0,-applied,0,0,0]
        super().step()
        if self.steps%20==0:self.trace[-1]['private_down_force_n']=applied

    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        path=REPORT/self.output.name/'result.json'
        result=json.loads(path.read_text(encoding='utf8'));result['scenario']=self.spec
        result['force_is_not_controller_input']=True
        result['physics_mode']='fixed contact-v2 model, transient COM force; no gripper opening fault'
        path.write_text(json.dumps(result,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenario',required=True);args=p.parse_args()
    spec=json.loads(Path(args.scenario).read_text(encoding='utf8'))
    assert set(spec)=={'label','mode','dx_m','dy_m','yaw_deg','down_force_n'}
    assert spec['mode'] in ('normal','empty') and abs(spec['dx_m'])<=.02 and abs(spec['dy_m'])<=.02
    assert abs(spec['yaw_deg'])<=20 and 0<=spec['down_force_n']<=2
    b=VariantBridge(spec);a=Actor(b.cal);outcome=None
    try:outcome=task(b,a)
    except BaseException as e:
        outcome=type(e).__name__+': '+str(e)
        import traceback;traceback.print_exc()
    finally:b.finish(outcome,a)


if __name__=='__main__':main()
