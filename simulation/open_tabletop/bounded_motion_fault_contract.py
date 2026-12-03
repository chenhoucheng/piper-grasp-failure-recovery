"""Versioned recording bounds;old task/fault thresholds remain unchanged."""
from simulation.open_tabletop.motion_fault_contract import PROFILES
from simulation.open_tabletop.dual_time_functional_runner_v2 import validate as validate_functional
RAW_CAP=700_000_000
LIVE_CAP=600_000_000
FINAL_RESERVE=1_350_000_000
TRIAL_PEAK=2_000_000_000
BATCH_PEAK=5_100_000_000

def validate(spec):
    assert spec['evaluation_condition']=='normal'
    assert spec['motion_fault_profile'] in PROFILES
    for k,v in PROFILES[spec['motion_fault_profile']].items():assert spec[k]==v,k
    assert spec['transport_fixture']==dict(latency_ns=10_000_000,latency_schedule_ns=[],drop_source_windows_ns=[],service_ns=40_000_000)
    assert spec['planned_raw_cap_bytes']==RAW_CAP and spec['storage_admission_bytes']==TRIAL_PEAK
    # Normalize only declared private sensor/recording fields for the unchanged
    # functional geometry,mechanical mechanism and fine-step validator.
    nominal={k:v for k,v in spec.items() if k not in ['transport_fixture','storage_admission_bytes','joint_fault','motion_fault_profile']}
    nominal.update(sensor_fault='none',sensor_fault_ticks=0,outages=[],planned_raw_cap_bytes=1_200_000_000)
    assert validate_functional(nominal)
    return True
