"""Private telemetry-loss schedule anchored to an actual approach exposure."""
class ExposureBranchFault:
    def __init__(self,profile):
        self.profile=dict(profile);self.armed=False;self.records=[]
    def before_control(self,*args):
        # Unlike phase-relative injection, arm only at a source acquisition.
        pass
    def at_source(self,phase,step,sequence,fixture,transport):
        if self.armed or phase!=self.profile['phase']:return
        p=self.profile;assert p==dict(phase='approach',delay_ticks=42,duration_ticks=200)
        assert fixture['drop_source_windows_ns']==[] and transport.config['drop_source_windows_ns']==[]
        lo=(step+42)*2000000;hi=lo+200*2000000
        fixture['drop_source_windows_ns']=[[lo,hi]];transport.config['drop_source_windows_ns']=[[lo,hi]];self.armed=True
        self.records.append(dict(phase=phase,phase_anchor_ns=step*2000000,armed_ns=step*2000000,trigger_source_sequence=sequence,
            trigger='first approach camera acquisition; next nominal100ms exposure minus16ms',drop_source_window_ns=[lo,hi],
            policy_reads_schedule=False,motor_reference_changed=False,gripper_command_changed=False))
