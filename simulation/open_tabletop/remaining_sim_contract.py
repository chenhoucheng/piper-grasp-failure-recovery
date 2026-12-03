"""Four fixed engineering gates, with unchanged task/controller thresholds."""
from simulation.open_tabletop.bounded_motion_fault_contract import validate as base
CASES={'dim65':(.65,0),'occlusion_short':(1.,400),'occlusion_persistent':(1.,15000),'far_no_plan':(1.,0)}
def validate(s):
    kind=s['vision_case'];assert kind in CASES
    assert (s['brightness_gain'],s['visual_occlusion_ticks'])==CASES[kind]
    assert s['motion_fault_profile']=='vision_remaining' and s['joint_fault'] is None
    assert (s['dx_m'],s['dy_m'])==((.35,.125) if kind=='far_no_plan' else (.014,.010))
    n={k:v for k,v in s.items() if k not in ['vision_case','brightness_gain','visual_occlusion_ticks']}
    n.update(motion_fault_profile='nominal_control',dx_m=.014,dy_m=.010)
    return base(n)
