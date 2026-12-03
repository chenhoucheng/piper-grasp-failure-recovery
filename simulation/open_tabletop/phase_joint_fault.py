"""Private phase-relative sensor injection;never changes motor references.

The transport config is shared by reference by the future adapter. Its first
drop window is armed before capture of the first sample in that window.
No schedule or phase anchor is supplied to perception or planning.
"""
class PhaseJointFault:
    def __init__(self,profile):
        self.profile=None if profile is None else dict(profile)
        self.anchor_step=None;self.armed=False;self.records=[]

    def before_control(self,phase,step,fixture,transport):
        p=self.profile
        if p is None or self.armed or phase!=p['phase']:return
        assert type(step) is int and step>=0
        assert fixture.get('drop_source_windows_ns',[])==[]
        self.anchor_step=step;lo=(step+p['delay_ticks'])*2_000_000;hi=lo+p['duration_ticks']*2_000_000
        assert hi>lo
        fixture['drop_source_windows_ns']=[[lo,hi]]
        if transport is not None:
            assert transport.config.get('drop_source_windows_ns',[])==[]
            transport.config['drop_source_windows_ns']=[[lo,hi]]
        self.armed=True
        self.records.append(dict(phase=phase,phase_anchor_ns=step*2_000_000,armed_ns=step*2_000_000,drop_source_window_ns=[lo,hi],
            policy_reads_schedule=False,motor_reference_changed=False,gripper_command_changed=False))
