"""Private fine timestep + scalar cuboid geometry + bounded logger composition."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import mujoco
from simulation.open_tabletop.lowering_gap_runner import StageGapBridge
from simulation.open_tabletop.early_roll_runner import EarlyRollBridge
from simulation.open_tabletop.variants import VariantBridge
from simulation.open_tabletop.run import REPORT
from simulation.open_tabletop.bounded_geometry_log import BoundedGeometryLog,sha


def low_span(qpos):
    w,x,y,z=qpos[11:15]
    half=abs(2*(x*z-w*y))*.024+abs(2*(y*z+w*x))*.016+abs(1-2*(x*x+y*y))*.018
    return qpos[10]-half,2*half


def streamed_early_finish(self,outcome,actor):
    # The only substituted parent finalizer is the former whole-array logger.
    VariantBridge.finish(self,outcome,actor)
    target=self.output/'private_step_geometry.npz';receipt=self.geometry.finalize(target)
    p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text())
    r['private_step_geometry']=dict(filename=target.name,sha256=receipt['final_archive_sha256'],samples=len(self.geometry),dt_s=float(self.model.opt.timestep),scope='private offline physics evaluation, never controller input')
    r['physics_mode']='unchanged contact-v2 model; bounded native logger and uniform fine timestep; no state reset after initialization'
    p.write_text(json.dumps(r,indent=2),encoding='utf8')


class StreamFineBridge(StageGapBridge):
    def __init__(self,spec):
        super().__init__(spec)
        assert self.steps==0 and len(self.geometry)==0 and self.model.opt.timestep==.0000625
        target=spec['native_step_ps'];assert target in [15_625_000,7_812_500]
        with np.load(self.output/'initial_integration_state.npz') as z:state=z['state'].copy();state_spec=z['state_spec'].item()
        self.model.opt.timestep=target/1e12;self.substeps=2_000_000_000//target;assert self.substeps in [128,256]
        mujoco.mj_forward(self.model,self.data);mujoco.mj_setState(self.model,self.data,state,state_spec)
        self._native_count=0;self._native_row=np.empty(23,dtype='<f8');self._table_id=self.model.geom('open_table').id
        self._robot_geoms={i for i in range(self.model.ngeom) if self.model.body(int(self.model.geom_bodyid[i])).name.startswith('link')}
        self.geometry=BoundedGeometryLog(self.output,self.geometry_columns(),8192,1_350_000_000,1_000_000_000)
        self.storage_reserve_bytes=1_350_000_000
    def integrate(self):
        row=self._native_row
        for _ in range(self.substeps):
            mujoco.mj_step(self.model,self.data);self._native_count+=1;low,span=low_span(self.data.qpos);contacts=0
            for c in self.data.contact[:self.data.ncon]:
                if c.exclude or c.efc_address<0:continue
                a,b=int(c.geom1),int(c.geom2)
                if (a==self._table_id and b in self._robot_geoms) or(b==self._table_id and a in self._robot_geoms):contacts+=1
            row[0]=self._native_count*self.model.opt.timestep;row[1:8]=[low,span,contacts,self.applied_force,0.,self.command,self.data.ctrl[6]]
            row[8:15]=self.data.qpos[8:15];row[15:21]=self.data.ctrl[:6];row[21:23]=self.applied_placement_force
            self.geometry.append(row)
    def finish(self,outcome,actor):
        original=EarlyRollBridge.finish;EarlyRollBridge.finish=streamed_early_finish
        try:super().finish(outcome,actor)
        finally:EarlyRollBridge.finish=original
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text());receipt=self.output/'bounded_geometry_receipt.json'
        r.update(bounded_geometry=dict(filename=receipt.name,sha256=sha(receipt)),backend_composition='StreamFineBridge.integrate and stream-only EarlyRollBridge finalizer; original actor/task and all other bridge methods',
            native_step_ps=self.spec['native_step_ps'],bounded_native_log=True)
        p.write_text(json.dumps(r,indent=2),encoding='utf8')
