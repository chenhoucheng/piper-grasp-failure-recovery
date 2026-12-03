"""Measured-cost full-task adapter on the sealed controller-clock v2 bridge.

Only wrist RGB-D and acquired/delivered q6 reach the task. Private physics is
kept for offline evaluation. No hardware APIs are imported or called here.
"""
from pathlib import Path
import gzip,hashlib,json,time
import numpy as np
from simulation.open_tabletop.controller_clock_bridge_v2 import ControllerClockBridgeV2
from simulation.open_tabletop.measured_service_gate import ceil_ticks
from simulation.sensor_only.joint_timeline import IMAGE_SCHEMA,decode_frame
from simulation.open_tabletop.project_storage_budget import ProjectStorageBudget

class ClockedFullBridge(ControllerClockBridgeV2):
    def __init__(self,spec):
        self.startup_complete=False;self.storage_budget=None
        super().__init__(spec)
        # Wait for the first delayed measurement without issuing a new path.
        while self.controller_time_ns()<spec['transport_fixture']['latency_ns']:self.step()
        self.joint_feedback();self.startup_complete=True
        root=next(p for p in Path(__file__).resolve().parents if (p/'maintenance/training_storage_policy_20261124.json').is_file())
        self.storage_budget=ProjectStorageBudget(root,self.output,spec.get('storage_admission_bytes',2_400_000_000))
        original_flush=self.geometry.flush
        def bounded_flush():
            if self.geometry.fill:
                self.storage_budget.before_write(self.geometry.fill*len(self.geometry.columns)*8+65536)
            return original_flush()
        self.geometry.flush=bounded_flush
    def _wall_clock(self):return time.perf_counter_ns()
    def step(self):
        if self.storage_budget is not None:self.storage_budget.poll()
        guard=self.startup_complete and not self.terminal_unknown and self.recovery_deadline_ns is None
        if guard:self._guard_current_joint()
        result=super().step()
        if guard:self._guard_current_joint()
        return result
    def persist_packet(self,path,packet):
        if self.storage_budget is not None:
            self.storage_budget.before_write(packet.rgb.nbytes+packet.depth_m.nbytes+1048576)
        m=packet.meta;meta={k:v for k,v in m.items() if k!='joint_time_ns'}
        meta.update(schema=IMAGE_SCHEMA,clock_domain=self.joint_clock,received_time_ns=m['rgb_time_ns']+22_000_000)
        self._staged_frame=decode_frame(meta,packet.rgb,packet.depth_m,self.cal,self.calhash)
        self._staged_path=Path(path);self._staged_image_impaired=False
        # Parent _source persists one aligned packet after22ms delivery; image
        # metadata is separate, image arrays are never duplicated in image_only.
    def compute_camera_signature_clocked(self,function,deadline_ns):
        start=self.controller_time_ns();begin=self._wall_clock();value=function();wall=self._wall_clock()-begin
        ticks=ceil_ticks(wall);target=start+ticks*2_000_000
        row=dict(start_ns=start,nominal_end_ns=target,deadline_ns=deadline_ns,actual_function_wall_ns=wall,
            scheduled_ticks=ticks,status='RUNNING',result_usable=False)
        self.bounded_services.append(row)
        try:
            while self.controller_time_ns()<min(target,deadline_ns):self.step()
        except BaseException as exc:
            row.update(status='ABORTED_JOINT_OR_CONTROL',end_ns=self.controller_time_ns(),error=type(exc).__name__+': '+str(exc));raise
        complete=self.controller_time_ns()==target
        row.update(status='COMPLETED' if complete else 'ABORTED_AT_CONTROLLER_DEADLINE',end_ns=self.controller_time_ns(),result_usable=complete)
        return value,complete
    def release_camera_hold(self):
        super().release_camera_hold();self.recovery_deadline_ns=None
    def finish(self,outcome,actor):
        if self.storage_budget is not None:self.storage_budget.begin_finalize()
        super().finish(outcome,actor)
        from simulation.open_tabletop.run import REPORT
        target=REPORT/self.output.name/'result.json';r=json.loads(target.read_text(encoding='utf8'))
        refs={}
        for name,rows in [('wire_captures',self.transport.captures),('wire_deliveries',self.transport.deliveries),
            ('control_journal',self.control_journal),('frame_transport',self.frame_transport),
            ('bounded_recovery_services',self.bounded_services),('recovery_joint_guards',self.recovery_joint_guards),
            ('joint_guard_incidents',self.joint_guard_incidents)]:
            f=self.output/(name+'.json.gz')
            with gzip.open(f,'wt',encoding='utf8') as z:json.dump(rows,z,separators=(',',':'))
            refs[name]=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(rows))
        np.savez_compressed(self.output/'private_q6_acquisition.npz',rows=np.asarray(self.acquisition_q6,dtype=float))
        if self.storage_budget is not None:
            self.storage_budget.poll(force=True)
            (self.output/'storage_budget_receipt.json').write_text(json.dumps(self.storage_budget.receipt(),indent=2),encoding='utf8')
        r.update(delayed_transport_records=refs,control_steps=self.steps,native_steps=self._native_count,
            joint_sensor_latency_declared_ns=self.spec['transport_fixture']['latency_ns'],
            archive_layout='one RGB-D/q-exposure packet per frame plus image metadata;delayed q6 acquisition/delivery independently logged',
            controller_clock_version=2,terminal_unknown=self.terminal_unknown,
            timing_model='current measured function/candidate costs;declared22ms camera;10ms supervisory q6;instant local motor PI;metadata/render/archive overhead excluded',
            full_task_entrypoint_version=1,hardware_commands=0,overall_acceptance=False,baseline_promotion=False)
        target.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
