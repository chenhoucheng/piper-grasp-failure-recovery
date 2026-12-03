"""Versioned current-q transactional controller on the frozen watchdog bridge.

Sensor acquisition below alone reads qpos[:6]. Online monitor/perception and
planning wrappers consume immutable image/q6 interfaces. RGB-D arrays share
the legacy packet archive; independent image metadata is saved separately.
"""
from pathlib import Path
from uuid import uuid4
from types import MappingProxyType
import gzip,hashlib,json,time
import numpy as np
from simulation.sensor_only.contract import decode,SCHEMA
from simulation.sensor_only.joint_timeline import (JOINT_SCHEMA,IMAGE_SCHEMA,JointTimeline,
    TimelineError,decode_joint,decode_frame,exposure_packet)
from simulation.open_tabletop.dual_time_gate import DualTimeCompletionGate
from simulation.open_tabletop.control_step_watchdog_bridge import ControlStepWatchdogBridge
from simulation.open_tabletop.causal_monitor_bridge import CausalPublicationUnknown
from simulation.open_tabletop.monitor_candidate import MonitorCandidate,CandidateError

class DualTimeControllerBridge(ControlStepWatchdogBridge):
    # A missing independent control sensor cannot manufacture a fresh-q hold.
    # Existing bounded visual recovery remains for stale images with valid q.
    recoverable_reasons=frozenset({'STALE_RGB'})
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.joint_clock=str(uuid4());self.joint_timeline=JointTimeline(self.session,self.joint_clock,self.calhash)
        self.dual_gate=DualTimeCompletionGate(self.cal,self.calhash)
        self.independent_joint_count=0;self.image_alignments=[];self.planning_joint_inputs=[]
        self.path_start_adoptions=[];self._pending_path_start_adoption=None
        self._staged_frame=None;self._staged_packet=None;self._last_frame=None
        (self.output/'frames').mkdir();self._joint_stream=gzip.open(self.output/'independent_joint_stream.jsonl.gz','wt',encoding='utf8')
        self._record_independent_joint()

    def _record_independent_joint(self):
        now=self.steps*2_000_000
        sample=decode_joint(dict(schema=JOINT_SCHEMA,session_id=self.session,sample_id=str(uuid4()),sequence=self.steps,
            clock_domain=self.joint_clock,time_ns=now,received_time_ns=now,calibration_sha256=self.calhash,available=True),
            np.degrees(self.data.qpos[:6]).copy())
        self.joint_timeline.accept(sample,now);self._joint_stream.write(json.dumps(sample.wire(),separators=(',',':'))+'\n');self.independent_joint_count+=1

    def step(self):
        previous=self.steps;native_before=self._native_count;item=self._pending_path_start_adoption
        if item is not None and not np.array_equal(self.reference,item['reference_deg']):
            item.update(status='SUPERSEDED_BEFORE_CONTROL');self._pending_path_start_adoption=None;item=None
        try:
            result=super().step()
            if item is not None:
                item.update(status='ADOPTED',control_start_ns=previous*2_000_000,control_end_ns=self.steps*2_000_000,
                    first_native_row_index=native_before,native_steps=self._native_count-native_before,actuated_q6_rad=self.data.ctrl[:6].tolist())
                self._pending_path_start_adoption=None
            return result
        except BaseException as exc:
            if item is not None:item.update(status='CONTROL_STEP_FAILED',exception_type=type(exc).__name__);self._pending_path_start_adoption=None
            raise
        finally:
            if self.steps!=previous:self._record_independent_joint()

    def _prepare_current_path_start(self,phase):
        feedback=self.joint_feedback();previous=self.reference.tolist();self.reference=np.array(feedback['q_deg'])
        item=dict(status='PENDING',phase=phase,publication_ns=self.steps*2_000_000,joint_source_ns=feedback['time_ns'],
            sample_id=feedback['sample_id'],reference_deg=self.reference.tolist(),previous_reference_deg=previous)
        self.path_start_adoptions.append(item);self._pending_path_start_adoption=item
        self.actions.append(dict(kind='CURRENT_Q_PATH_START',time_s=self.steps*.002,phase=phase,reference_deg=self.reference.tolist(),
            joint_time_ns=feedback['time_ns'],measured_joint_sample_id=feedback['sample_id']))

    def move(self,goal,phase,monitor):
        self._prepare_current_path_start(phase)
        return super().move(goal,phase,monitor)

    def joint_feedback(self):
        sample=self.joint_timeline.current(self.steps*2_000_000);m=sample.meta
        row=dict(sample_id=m['sample_id'],time_ns=m['time_ns'],q_deg=list(sample.q_deg))
        self.joint_samples.append(row);return row

    def _rejection_hold(self,reason,packet,row):
        if reason in {'STALE_CURRENT_Q6','CURRENT_JOINT_UNAVAILABLE','CURRENT_JOINT_MISSING','JOINT_STREAM_IDENTITY','CLOCK_ROLLBACK','GATE_CLOCK_ROLLBACK'}:
            row.update(status='REJECTED_NO_CURRENT_JOINT',result_accepted=False,rejection_reason=reason,
                previous_reference_retained=True,new_measured_joint_hold_published=False)
            self.actions.append(dict(kind='CURRENT_JOINT_UNKNOWN_RETAIN_LAST_REFERENCE',time_s=self.steps*.002,phase=self.phase,reason=reason,
                reference_deg=self.reference.tolist(),gripper_command_unchanged=True))
            raise CausalPublicationUnknown(reason)
        return super()._rejection_hold(reason,packet,row)

    def persist_packet(self,path,packet):
        m=packet.meta;now=self.steps*2_000_000;assert m['rgb_time_ns']==now
        pose=self.joint_timeline.exposure(now,now)
        # Received time is the declared future delivery stamp, archived now;
        # no frame reaches the policy until the inherited22ms service finishes.
        image_meta={k:v for k,v in m.items() if k!='joint_time_ns'}
        image_meta.update(schema=IMAGE_SCHEMA,clock_domain=self.joint_clock,received_time_ns=now+22_000_000)
        frame=decode_frame(image_meta,packet.rgb,packet.depth_m,self.cal,self.calhash)
        legacy=dict(m,joint_time_ns=pose.meta['time_ns'],received_time_ns=now+22_000_000)
        adapted=decode(legacy,frame.rgb,frame.depth_m,np.array(pose.q_deg),self.cal,self.calhash)
        # The unchanged archive writer verifies the actual adapted payload.
        super().persist_packet(path,adapted)
        (self.output/'frames'/f"{m['sequence']:05d}.json").write_text(frame.metadata_json,encoding='utf8')
        self._staged_frame=frame;self._staged_packet=adapted

    def _source(self,phase,consumer):
        before=self.seq;returned=None
        try:
            returned=super()._source(phase,consumer)
        finally:
            if self.seq>before:
                frame=self._staged_frame;packet,pose=exposure_packet(frame,self.joint_timeline,self.cal,self.calhash,self.steps*2_000_000)
                assert np.array_equal(packet.q_deg,self._staged_packet.q_deg)
                row=self.delivery[-1];assert row['frame_id']==frame.meta['frame_id']
                self.image_alignments.append(dict(frame_id=row['frame_id'],sequence=row['sequence'],source_ns=row['source_ns'],ready_ns=row['ready_ns'],
                    channel_delivered=row['channel_delivered'],exposure_joint_sample_id=pose.meta['sample_id'],exposure_joint_time_ns=pose.meta['time_ns'],
                    exposure_q_deg=list(pose.q_deg),clock_domain=self.joint_clock))
                if row['channel_delivered']:self._last_packet=packet;self._last_frame=frame
        return None if returned is None else self._last_packet

    def _evaluate_monitor(self,packet,callback,deadline_ns=None):
        start=self.steps*2_000_000
        row=dict(frame_id=packet.meta['frame_id'],sequence=packet.meta['sequence'],source_ns=packet.meta['rgb_time_ns'],
            joint_source_ns=packet.meta['joint_time_ns'],exposure_joint_source_ns=packet.meta['joint_time_ns'],
            service_start_ns=start,phase=self.phase,reference_before_service_deg=self.reference.tolist(),gripper_command_before=self.command)
        self.publications.append(row);candidate=None;failure=None;begin=self._wall_clock()
        try:
            request,aligned=self.dual_gate.reserve(self._last_frame,start,self.joint_timeline)
            assert np.array_equal(aligned.q_deg,packet.q_deg)
        except TimelineError as exc:
            error=self._rejection_hold(str(exc),packet,row);raise error
        try:candidate=MonitorCandidate(callback,packet)
        except BaseException as exc:failure=exc
        wall=self._wall_clock()-begin;token=self.dual_gate.bind(request,wall)
        # Compatibility shape lets the unchanged bounded service/cancellation
        # machinery operate on an opaque credential through the adapter below.
        service_token=MappingProxyType(dict(service_end_ns=token.service_end_ns,dual_time_token=token))
        row.update(charged_ticks=token.charged_ticks,nominal_service_end_ns=token.service_end_ns,callback_wall_ns=wall,
            stop_requested=False if candidate is None else candidate.stop,
            exposure_joint_sample_id=token.exposure_sample.meta['sample_id'])
        if candidate is not None:row['candidate']=candidate.receipt
        self.computations.append(dict(start_step=self.steps,wall_ns=wall,phase=self.phase,scheduled_ticks=token.charged_ticks,kind='rgb_monitor'))
        # Parent method calls completion_gate.cancel on abort. Preserve its
        # behavior with an adapter and restore the original object afterwards.
        old_gate=self.completion_gate
        class Cancellation:
            def cancel(_,credential):return self.dual_gate.cancel(credential['dual_time_token'])
        self.completion_gate=Cancellation()
        try:self._advance_monitor_service(service_token,row,candidate,deadline_ns)
        finally:self.completion_gate=old_gate
        now=self.steps*2_000_000
        row.update(service_end_ns=now,reference_after_service_before_publication_deg=self.reference.tolist(),gripper_command_after_service=self.command)
        if failure is not None:
            self.dual_gate.cancel(token);row['candidate_exception']=type(failure).__name__+': '+str(failure)
            raise self._rejection_hold('MONITOR_CANDIDATE_ERROR',packet,row) from failure
        try:accepted,reason,proof=self.dual_gate.complete(token,now,self._last_frame,self.joint_timeline)
        except TimelineError as exc:
            self.dual_gate.cancel(token);accepted,reason,proof=False,str(exc),None
        row.update(result_accepted=accepted,completion_metadata_accepted=accepted,admission_reason=reason,result_completed_ns=now)
        if not accepted:
            candidate.discard(reason);error=self._rejection_hold(reason,packet,row)
            return False,reason,row,candidate,error
        current=proof['current_sample'];row.update(joint_source_ns=current.meta['time_ns'],current_joint_sample_id=current.meta['sample_id'],
            current_q_deg=list(current.q_deg),current_joint_age_ns=now-current.meta['time_ns'],image_age_ns=now-packet.meta['rgb_time_ns'])
        commit_begin=time.perf_counter_ns()
        try:candidate.commit(now)
        except CandidateError as exc:
            if candidate.status=='PENDING':candidate.discard(str(exc))
            raise self._rejection_hold('CANDIDATE_COMMIT_CONFLICT',packet,row) from exc
        finally:row['state_commit_wall_ns']=time.perf_counter_ns()-commit_begin
        row.update(status='ACCEPTED',reference_published_ns=None)
        return candidate.stop,'ACCEPTED',row,candidate,None

    def _publish_stop(self,packet,row,forced=False):
        if self.phase in ['transport','held_check']:
            self.reference=np.array(row['current_q_deg'],dtype=float)
            row.update(reference_published_ns=self.steps*2_000_000,published_reference_deg=self.reference.tolist())
            self.actions.append(dict(kind='SENSOR_Q_HOLD_REFERENCE',time_s=self.steps*.002,phase=self.phase,source_frame_id=packet.meta['frame_id'],
                source_ns=row['joint_source_ns'],measured_joint_sample_id=row['current_joint_sample_id'],reference_deg=self.reference.tolist(),
                gripper_command_unchanged=True,service_end_ns=row['service_end_ns'],reference_source='independent current measured q6 admitted at completion;exposure q retained for image geometry'))
        self.actions.append(dict(kind='FREEZE_REFERENCE',time_s=self.steps*.002,phase=self.phase,source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],
            reference_deg=self.reference.tolist(),freshness_reobservation_forced=forced))
        self._register_publication_rows([row]);self.monitor_stop=True

    def finish(self,outcome,actor):
        if self._pending_path_start_adoption is not None:self._pending_path_start_adoption.update(status='NOT_ADOPTED_AT_END');self._pending_path_start_adoption=None
        self._joint_stream.close();super().finish(outcome,actor)
        from simulation.open_tabletop.run import REPORT
        target=REPORT/self.output.name/'result.json';r=json.loads(target.read_text(encoding='utf8'))
        for key,rows in [('image_exposure_alignments',self.image_alignments),('planning_joint_inputs',self.planning_joint_inputs),('path_start_adoptions',self.path_start_adoptions)]:
            path=self.output/(key+'.json.gz')
            with gzip.open(path,'wt',encoding='utf8') as f:json.dump(rows,f,separators=(',',':'))
            r[key]=dict(filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(rows))
        path=self.output/'independent_joint_stream.jsonl.gz'
        r.update(independent_joint_stream=dict(filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),samples=self.independent_joint_count),sensor_session_id=self.session,
            dual_time_controller=True,joint_clock_domain=self.joint_clock,joint_sensor_period_ns=2_000_000,joint_sensor_latency_declared_ns=0,
            current_q_publication_age_limit_ns=30_000_000,exposure_alignment_max_skew_ns=2_000_000,
            archive_layout='independent image metadata sidecars;RGB-D arrays shared with legacy perception-adapter NPZ;q6 history independently recorded',
            monitor_wall_scope='new metadata/history admission plus isolated frozen candidate;binding/commit/recording overhead diagnostic or unbilled',
            old_task_successes_not_inherited=True,hardware_clock_sync_validated=False,overall_acceptance=False,baseline_promotion=False)
        target.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
