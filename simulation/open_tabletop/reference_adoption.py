"""Non-mutating publication-to-successful-control adoption observer."""
from uuid import uuid4
import numpy as np


class AdoptionMixin:
    def __init__(self,*args,**kwargs):
        self.adoptions=[];self._pending_adoption=None
        super().__init__(*args,**kwargs)

    def _register_publication_rows(self,rows):
        for row in rows:
            if 'publication_id' in row:continue
            pub=row.get('reference_published_ns');kind='MONITOR_HOLD';target=row.get('published_reference_deg');joint_ns=row.get('joint_source_ns')
            if pub is None and row.get('status')=='REJECTED':
                pub=row['rejection_hold_ns'];kind='REJECTION_Q_HOLD'
                action=next(a for a in reversed(self.actions) if a['kind']=='CAUSAL_REJECTED_RESULT_Q_HOLD' and a['source_frame_id']==row['frame_id'])
                target=action['reference_deg'];joint_ns=action['joint_time_ns']
            if pub is None:continue
            if self._pending_adoption is not None:self._pending_adoption.update(status='SUPERSEDED_BY_PUBLICATION',superseded_ns=pub)
            item=dict(publication_id=str(uuid4()),kind=kind,source_frame_id=row['frame_id'],joint_source_ns=joint_ns,publication_ns=pub,reference_deg=list(target),status='PENDING')
            row['publication_id']=item['publication_id'];self.adoptions.append(item);self._pending_adoption=item

    def tick(self,callback):
        before=len(self.publications)
        try:return super().tick(callback)
        finally:self._register_publication_rows(self.publications[before:])

    def step(self):
        item=self._pending_adoption;start=self.steps*2_000_000;native_before=self._native_count
        if item is not None and not np.array_equal(self.reference,item['reference_deg']):
            item.update(status='SUPERSEDED_BEFORE_CONTROL',superseded_ns=start);self._pending_adoption=None;item=None
        try:result=super().step()
        except BaseException as exc:
            if item is not None:
                item.update(status='CONTROL_STEP_FAILED',failure=type(exc).__name__,attempted_control_start_ns=start,native_steps_executed=self._native_count-native_before)
                self._pending_adoption=None
            raise
        if item is not None:
            assert self.steps*2_000_000==start+2_000_000 and self._native_count-native_before==self.substeps
            item.update(status='ADOPTED',control_start_ns=start,control_end_ns=self.steps*2_000_000,
                first_native_end_ps=start*1000+self.spec['native_step_ps'],last_native_end_ps=self.steps*2_000_000_000,
                first_native_row_index=native_before,native_steps=self.substeps,actuated_q6_rad=self.data.ctrl[:6].tolist())
            self._pending_adoption=None
        return result

    def finalize_adoption_status(self):
        if self._pending_adoption is not None:
            self._pending_adoption.update(status='NOT_ADOPTED_AT_END');self._pending_adoption=None
