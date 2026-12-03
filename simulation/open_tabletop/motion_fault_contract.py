"""Bounded future moving-sensor cohort admission;no simulator is imported.

This contract is not used by the frozen pose8 source bundle.
"""
from simulation.open_tabletop.dual_time_functional_runner_v2 import validate as validate_functional

PROFILES={
    'nominal_control':dict(sensor_fault='none',sensor_fault_ticks=0,outages=[],joint_fault=None),
    'camera_short':dict(sensor_fault='none',sensor_fault_ticks=0,outages=[dict(phase='approach',delay_ticks=250,duration_ticks=400)],joint_fault=None),
    'camera_long':dict(sensor_fault='none',sensor_fault_ticks=0,outages=[dict(phase='approach',delay_ticks=250,duration_ticks=4000)],joint_fault=None),
    'joint_loss':dict(sensor_fault='none',sensor_fault_ticks=0,outages=[],joint_fault=dict(phase='approach',delay_ticks=250,duration_ticks=200)),
    'depth_missing_short':dict(sensor_fault='depth_missing',sensor_fault_ticks=400,outages=[],joint_fault=None),
}

def validate(spec):
    assert spec['evaluation_condition']=='normal','SENSOR_COHORT_DOES_NOT_MIX_MECHANICAL_INJECTIONS'
    profile=spec['motion_fault_profile'];assert profile in PROFILES
    for key,value in PROFILES[profile].items():assert spec[key]==value,('FAULT_PROFILE_MISMATCH',key)
    transport=spec['transport_fixture']
    assert transport==dict(latency_ns=10_000_000,latency_schedule_ns=[],drop_source_windows_ns=[],service_ns=40_000_000)
    assert spec['storage_admission_bytes']==2_400_000_000
    # Reuse the old task geometry,mechanical forces,step size and archive cap.
    # Only the explicitly registered private sensor fields are normalized.
    nominal={k:v for k,v in spec.items() if k not in ['transport_fixture','storage_admission_bytes','motion_fault_profile','joint_fault']}
    nominal.update(sensor_fault='none',sensor_fault_ticks=0,outages=[])
    assert validate_functional(nominal)
    return True
