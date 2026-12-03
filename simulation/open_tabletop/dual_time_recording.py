"""Preserve controller metadata before the inherited result finalizer runs."""
import gzip,hashlib,json
import numpy as np

def save_terminal_snapshot(bridge,outcome,actor,clocks):
    def encode(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    path=bridge.output/'pre_finalize_controller_snapshot.json.gz'
    payload=dict(scope='pre-finalizer snapshot;pending adoption statuses may later be finalized',outcome=outcome,
        control_steps=bridge.steps,native_steps=bridge._native_count,events=actor.events,event_decision_clock=clocks,
        actions=bridge.actions,publications=bridge.publications,reference_adoptions=bridge.adoptions,
        watchdog_events=bridge.watchdog_events,path_start_adoptions=bridge.path_start_adoptions,
        image_exposure_alignments=bridge.image_alignments,planning_joint_inputs=bridge.planning_joint_inputs)
    with gzip.open(path,'wt',encoding='utf8') as f:json.dump(payload,f,default=encode,separators=(',',':'))
    return dict(filename=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scope=payload['scope'])
