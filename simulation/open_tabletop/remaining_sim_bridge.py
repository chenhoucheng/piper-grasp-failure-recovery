"""Private camera exposure/occlusion, preserving bitwise pre-transform pixels."""
from pathlib import Path
import hashlib,json
import numpy as np
from simulation.sensor_only.contract import decode
from simulation.open_tabletop.bounded_motion_fault_bridge import BoundedMotionFaultBridge
class RemainingSimBridge(BoundedMotionFaultBridge):
    def __init__(self,spec):
        self.visual_start=None;self.camera_transform_records=[]
        super().__init__(spec);(self.output/'private_camera_originals').mkdir()
    def persist_packet(self,path,packet):
        spec=self.spec;kind=spec['vision_case'];stamp=packet.meta['rgb_time_ns'];step=stamp//2000000
        if kind.startswith('occlusion') and self.visual_start is None and self.first_transport_step is not None and step-self.first_transport_step>=300:self.visual_start=step
        hidden=self.visual_start is not None and 0<=step-self.visual_start<spec['visual_occlusion_ticks']
        gain=spec['brightness_gain'];changed=hidden or gain!=1.
        rgb=packet.rgb;depth=packet.depth_m;original_rgb_hash=hashlib.sha256(rgb.tobytes()).hexdigest();original_depth_hash=hashlib.sha256(depth.tobytes()).hexdigest();original=None
        if changed:
            self.storage_budget.before_write(rgb.nbytes+depth.nbytes+65536)
            original=self.output/'private_camera_originals'/f"{packet.meta['sequence']:05d}.npz"
            np.savez_compressed(original,rgb=rgb,depth_m=depth)
            if gain!=1.:rgb=np.clip(rgb.astype(float)*gain,0,255).astype(np.uint8)
            if hidden:rgb=np.full_like(rgb,80);depth=np.full_like(depth,np.nan)
            packet=decode(packet.meta,rgb,depth,packet.q_deg,self.cal,self.calhash)
        super().persist_packet(path,packet);self._staged_image_impaired=changed
        self.camera_transform_records.append(dict(sequence=packet.meta['sequence'],frame_id=packet.meta['frame_id'],source_ns=stamp,gain=gain,occluded=hidden,changed=changed,
            first_transport_step=self.first_transport_step,visual_start_step=self.visual_start,original_rgb_sha256=original_rgb_hash,original_depth_sha256=original_depth_hash,
            delivered_rgb_sha256=hashlib.sha256(packet.rgb.tobytes()).hexdigest(),delivered_depth_sha256=hashlib.sha256(packet.depth_m.tobytes()).hexdigest(),
            original_file=None if original is None else str(original.relative_to(self.output)),original_file_sha256=None if original is None else hashlib.sha256(original.read_bytes()).hexdigest()))
    def finish(self,outcome,actor):
        super().finish(outcome,actor)
        f=self.output/'camera_transforms.json';f.write_text(json.dumps(self.camera_transform_records,separators=(',',':')),encoding='utf8')
        from simulation.open_tabletop.run import REPORT
        target=REPORT/self.output.name/'result.json';r=json.loads(target.read_text(encoding='utf8'));r.update(camera_transforms=dict(filename=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()),visual_occlusion_start_step=self.visual_start,vision_case=self.spec['vision_case'],private_original_pixels_never_policy_input=True,legacy_sensor_delivery_evidence_scope='pre-transform renderer diagnostics;actual transmitted pixels proven by camera_transforms and frame_transport',visibility_scope='registered whole-frame brightness or timed occlusion;far admission has no visual perturbation');target.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
