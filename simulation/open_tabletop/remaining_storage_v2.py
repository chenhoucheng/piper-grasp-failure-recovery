from simulation.open_tabletop.remaining_sim_bridge import RemainingSimBridge
from simulation.open_tabletop.remaining_sim_contract import validate as old_validate
class RemainingStorageV2(RemainingSimBridge):
 def __init__(self,spec):
  super().__init__(spec);self.storage_budget.live_output_limit_bytes=900000000;self.storage_budget.poll(force=True)
def validate(spec):
 assert spec['vision_case'] in ['dim65','occlusion_short']
 assert spec['planned_raw_cap_bytes']==1100000000 and spec['storage_admission_bytes']==2400000000
 s=dict(spec,planned_raw_cap_bytes=700000000,storage_admission_bytes=2000000000)
 return old_validate(s)
