"""Commit isolated monitor proposals after admission; bounded transport recovery."""
from pathlib import Path
import gzip,hashlib,json,time
import numpy as np
from simulation.open_tabletop.measured_fine_bridge import MeasuredFineBridge
from simulation.open_tabletop.causal_monitor_bridge import CausalPublicationUnknown
from simulation.open_tabletop.causal_publication_gate import CompletionRejected
from simulation.open_tabletop.monitor_candidate import MonitorCandidate,CandidateError,request_fresh_reobservation


class TransactionalRecoveryMixin:
    recovery_budget_ns=600_000_000
    recovery_max_new_sources=3
    recoverable_reasons=frozenset({'STALE_Q6','STALE_RGB'})
    def __init__(self,*args,**kwargs):
        self.freshness_recoveries=[];self._active_freshness_recovery=None;super().__init__(*args,**kwargs)

    def step(self):
        rec=self._active_freshness_recovery
        if rec is None:return super().step()
        assert np.array_equal(self.reference,rec['hold_reference_updates'][-1]['reference_deg']),'PATH_REFERENCE_ADVANCED_DURING_FRESHNESS_HOLD'
        assert self.command==rec['gripper_command'],'GRIP_CHANGED_DURING_FRESHNESS_HOLD'
        start=self.steps*2_000_000;index=self._native_count;reference=self.reference.tolist()
        result=super().step()
        rec['successful_hold_controls'].append(dict(start_ns=start,end_ns=self.steps*2_000_000,reference_deg=reference,gripper_command=self.command,
            first_native_row_index=index,native_steps=self._native_count-index,actuated_q6_rad=self.data.ctrl[:6].tolist()))
        return result

    def _rejection_hold(self,reason,packet,row):
        row.update(result_accepted=False,rejection_reason=reason)
        try:self._reject_completion(reason,packet,row)
        except CausalPublicationUnknown as exc:
            # Register before the first recovery integration step, not when the
            # outer tick eventually returns. The inherited observer records its
            # successful control adoption without altering the command.
            self._register_publication_rows([row])
            rec=self._active_freshness_recovery
            if rec is not None:rec['hold_reference_updates'].append(dict(time_ns=self.steps*2_000_000,reference_deg=self.reference.tolist(),publication_id=row['publication_id']))
            return exc
        raise AssertionError('rejection must hold and raise')

    def _advance_monitor_service(self,token,row,candidate,deadline_ns):
        try:
            while self.steps*2_000_000<token['service_end_ns']:
                if deadline_ns is not None and (self.steps+1)*2_000_000>deadline_ns:
                    self.completion_gate.cancel(token)
                    if candidate is not None:candidate.discard('RECOVERY_SERVICE_DEADLINE')
                    row.update(status='RECOVERY_SERVICE_DEADLINE',result_accepted=False,service_abort_ns=self.steps*2_000_000)
                    raise CausalPublicationUnknown('FRESHNESS_RECOVERY_DEADLINE')
                self._check_age();self.step()
            self._check_age()
        except BaseException as exc:
            self.completion_gate.cancel(token)
            if candidate is not None and candidate.status=='PENDING':candidate.discard('SERVICE_ABORTED_'+type(exc).__name__)
            if row.get('status')!='RECOVERY_SERVICE_DEADLINE':row.update(status='SERVICE_ABORTED',result_accepted=False,service_abort_ns=self.steps*2_000_000,exception_type=type(exc).__name__)
            raise

    def _evaluate_monitor(self,packet,callback,deadline_ns=None):
        row=dict(frame_id=packet.meta['frame_id'],sequence=packet.meta['sequence'],source_ns=packet.meta['rgb_time_ns'],joint_source_ns=packet.meta['joint_time_ns'],
            service_start_ns=self.steps*2_000_000,phase=self.phase,reference_before_service_deg=self.reference.tolist(),gripper_command_before=self.command)
        self.publications.append(row)
        try:request=self.completion_gate.reserve(packet.meta,self.steps*2_000_000)
        except CompletionRejected as exc:
            error=self._rejection_hold(str(exc),packet,row);raise error
        candidate=None;failure=None;begin=self._wall_clock()
        try:candidate=MonitorCandidate(callback,packet)
        except BaseException as exc:failure=exc
        wall=self._wall_clock()-begin;token=self.completion_gate.bind(request,wall)
        row.update(charged_ticks=token['charged_ticks'],nominal_service_end_ns=token['service_end_ns'],callback_wall_ns=wall,
            stop_requested=False if candidate is None else candidate.stop)
        if candidate is not None:row['candidate']=candidate.receipt
        self.computations.append(dict(start_step=self.steps,wall_ns=wall,phase=self.phase,scheduled_ticks=token['charged_ticks'],kind='rgb_monitor'))
        self._advance_monitor_service(token,row,candidate,deadline_ns)
        row.update(service_end_ns=self.steps*2_000_000,reference_after_service_before_publication_deg=self.reference.tolist(),gripper_command_after_service=self.command)
        if failure is not None:
            self.completion_gate.cancel(token);row['candidate_exception']=type(failure).__name__+': '+str(failure)
            raise self._rejection_hold('MONITOR_CANDIDATE_ERROR',packet,row) from failure
        accepted,reason=self.completion_gate.complete(token,self.steps*2_000_000,self._last_packet.meta)
        row.update(result_accepted=accepted,completion_metadata_accepted=accepted,admission_reason=reason,result_completed_ns=self.steps*2_000_000)
        if not accepted:
            candidate.discard(reason);error=self._rejection_hold(reason,packet,row)
            return False,reason,row,candidate,error
        commit_begin=time.perf_counter_ns()
        try:candidate.commit(self.steps*2_000_000)
        except CandidateError as exc:
            if candidate.status=='PENDING':candidate.discard(str(exc))
            raise self._rejection_hold('CANDIDATE_COMMIT_CONFLICT',packet,row) from exc
        finally:row['state_commit_wall_ns']=time.perf_counter_ns()-commit_begin
        row.update(status='ACCEPTED',reference_published_ns=None)
        return candidate.stop,'ACCEPTED',row,candidate,None

    def _publish_stop(self,packet,row,forced=False):
        if self.phase in ['transport','held_check']:
            self.reference=packet.q_deg.copy();row.update(reference_published_ns=self.steps*2_000_000,published_reference_deg=self.reference.tolist())
            self.actions.append(dict(kind='SENSOR_Q_HOLD_REFERENCE',time_s=self.steps*.002,phase=self.phase,source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['joint_time_ns'],
                reference_deg=self.reference.tolist(),gripper_command_unchanged=True,service_end_ns=row['service_end_ns'],reference_source='admitted original packet q6; current30ms guard unchanged'))
        self.actions.append(dict(kind='FREEZE_REFERENCE',time_s=self.steps*.002,phase=self.phase,source_frame_id=packet.meta['frame_id'],source_ns=packet.meta['rgb_time_ns'],
            reference_deg=self.reference.tolist(),freshness_reobservation_forced=forced))
        self._register_publication_rows([row]);self.monitor_stop=True

    def _recover_transport_source(self,callback,trigger,error):
        start=self.steps*2_000_000;deadline=start+self.recovery_budget_ns
        rec=dict(start_ns=start,deadline_ns=deadline,phase=self.phase,max_new_sources=self.recovery_max_new_sources,trigger_frame_id=trigger.meta['frame_id'],
            trigger_reason=str(error),source_attempts=[],status='HOLDING',gripper_command=self.command,successful_hold_controls=[],
            hold_reference_updates=[dict(time_ns=start,reference_deg=self.reference.tolist(),publication_id=self.publications[-1]['publication_id'])])
        self.freshness_recoveries.append(rec);self._active_freshness_recovery=rec
        try:
            while self.steps*2_000_000<deadline and len(rec['source_attempts'])<self.recovery_max_new_sources:
                self._check_age()
                if self._last_source_step is not None and self.steps-self._last_source_step<50:self.step();continue
                # Capture is indivisible22ms. Do not start it outside the budget.
                if (self.steps+11)*2_000_000>deadline:self.step();continue
                packet=self._source(self.phase,'freshness_recovery')
                if packet is None:continue
                attempt=dict(frame_id=packet.meta['frame_id'],sequence=packet.meta['sequence'],source_ns=packet.meta['rgb_time_ns']);rec['source_attempts'].append(attempt)
                stop,reason,row,candidate,rejected=self._evaluate_monitor(packet,callback,deadline)
                attempt.update(reason=reason,completed_ns=self.steps*2_000_000)
                if rejected is not None:
                    if reason not in self.recoverable_reasons:raise rejected
                    continue
                # Even a good no-stop result cannot resume the elapsed old path.
                # Route through the original three-frame visual reconfirmation
                # and fresh-q replan machinery instead.
                forced=not stop
                if forced:request_fresh_reobservation(candidate.owner,packet,self.steps*2_000_000,'freshness_recovery_requires_visual_reconfirmation')
                self._publish_stop(packet,row,forced)
                rec.update(status='RESOLVED_TO_VISUAL_REOBSERVATION',end_ns=self.steps*2_000_000,resolution_frame_id=packet.meta['frame_id'],forced_uncertainty_pause=forced)
                return True
            rec.update(status='EXHAUSTED',end_ns=self.steps*2_000_000,reason='NEW_SOURCE_LIMIT' if len(rec['source_attempts'])>=self.recovery_max_new_sources else 'DEADLINE')
            raise CausalPublicationUnknown('FRESHNESS_RECOVERY_EXHAUSTED')
        except BaseException as exc:
            if rec['status']=='HOLDING':rec.update(status='ABORTED',end_ns=self.steps*2_000_000,exception_type=type(exc).__name__,reason=str(exc))
            raise
        finally:self._active_freshness_recovery=None

    def tick(self,callback):
        assert self.spec['receiver']=='periodic';self._check_age()
        if self._last_source_step is None or self.steps-self._last_source_step>=50:
            packet=self._source(self.phase,'monitor' if callback else 'background')
            if packet is not None and callback:
                stop,reason,row,candidate,error=self._evaluate_monitor(packet,callback)
                if error is not None:
                    eligible=self.phase in ['transport','held_check'] and getattr(callback,'__name__',None)=='transport_monitor'
                    if eligible and reason in self.recoverable_reasons:return self._recover_transport_source(callback,packet,error)
                    raise error
                if stop:self._publish_stop(packet,row);return True
        self._check_age();return False


class TransactionalFineBridge(TransactionalRecoveryMixin,MeasuredFineBridge):
    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        from simulation.open_tabletop.run import REPORT
        f=self.output/'freshness_recoveries.json.gz'
        with gzip.open(f,'wt',encoding='utf8') as stream:json.dump(self.freshness_recoveries,stream,separators=(',',':'))
        p=REPORT/self.output.name/'result.json';r=json.loads(p.read_text())
        r.update(freshness_recoveries=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rows=len(self.freshness_recoveries)),
            monitor_state_commit='isolated candidates; state and actor event commit only after completed metadata admission',
            freshness_recovery_scope='transport_monitor in transport/held_check only;600ms and3 new sources, then original visual reconfirmation and fresh-q replan; other phases/reasons terminate',
            monitor_wall_scope='candidate construction, isolated frozen callback and validation; event/state commit overhead is diagnostic/unbilled',
            original_actor_and_task_files_unchanged=True,baseline_promotion=False,overall_acceptance=False)
        p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
