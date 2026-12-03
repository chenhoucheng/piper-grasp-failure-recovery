"""Keep acquired RGB-D even if no valid exposure-q packet can be formed."""
from pathlib import Path
import hashlib
from simulation.sensor_only.joint_timeline import save_frame,load_frame
from simulation.sensor_only.contract import load_packet

class SourceFramePreserver:
    def __init__(self,output,calibration,digest):
        self.output=Path(output).resolve();self.directory=self.output/'image_only';self.directory.mkdir(exist_ok=True)
        assert self.directory.resolve().parent==self.output
        self.calibration=calibration;self.digest=digest;self.records=[]
    def stage(self,frame):
        p=self.directory/f"{frame.meta['sequence']:05d}.npz";assert not p.exists()
        save_frame(p,frame);decoded=load_frame(p,self.calibration,self.digest)
        assert decoded.metadata_json==frame.metadata_json
        assert decoded.rgb.tobytes()==frame.rgb.tobytes() and decoded.depth_m.tobytes()==frame.depth_m.tobytes()
        return p
    def complete(self,sequence,packet_path,alignment):
        p=(self.directory/f'{sequence:05d}.npz').resolve();assert p.parent==self.directory and p.is_file()
        image=load_frame(p,self.calibration,self.digest);row=dict(sequence=sequence,frame_id=image.meta['frame_id'],alignment=alignment,
            strict_image_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),image_only_retained=True,synthetic_q_added=False)
        self.records.append(row)
        if alignment=='PAIRED':
            packet=load_packet(packet_path,self.calibration,self.digest)
            for k in ['frame_id','sequence','session_id','calibration_sha256','rgb_time_ns','depth_time_ns','received_time_ns']:assert packet.meta[k]==image.meta[k],k
            assert packet.rgb.tobytes()==image.rgb.tobytes() and packet.depth_m.tobytes()==image.depth_m.tobytes()
            row.update(aligned_packet_sha256=hashlib.sha256(Path(packet_path).read_bytes()).hexdigest(),pixel_payloads_bitwise_equal=True,image_only_retained=False)
            p.unlink()
        else:
            assert not Path(packet_path).exists(),'UNPAIRED_FRAME_MUST_NOT_HAVE_FABRICATED_Q_PACKET'
            row.update(reason='unaligned_or_uncommitted_capture_retained',pixel_payloads_bitwise_preserved=True)
        return row
