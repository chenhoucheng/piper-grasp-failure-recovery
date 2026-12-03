"""Lossless standard-NPZ ZIP-LZMA repacking; observation values do not change."""
from pathlib import Path
import hashlib
import json
import time
import zipfile


def write_packet_lzma(path,packet):
    import io
    import numpy as np
    arrays=dict(metadata_json=np.array(packet.metadata_json),rgb=packet.rgb,depth_m=packet.depth_m,q_deg=packet.q_deg)
    payloads={}
    for name,array in arrays.items():
        buffer=io.BytesIO();np.lib.format.write_array(buffer,array,allow_pickle=False);payloads[name+'.npy']=buffer.getvalue()
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_LZMA) as target:
        for name,value in payloads.items():target.writestr(name,value)
    with zipfile.ZipFile(path) as check:assert all(check.read(name)==value for name,value in payloads.items())
    digest=hashlib.sha256()
    for name,value in sorted(payloads.items()):digest.update(name.encode());digest.update(value)
    return dict(npy_payload_sha256=digest.hexdigest(),npy_payload_bitwise_verified=True,archive_bytes=Path(path).stat().st_size)


def repack(path,codec=zipfile.ZIP_LZMA):
    path=Path(path);temporary=path.with_suffix('.npz.tmp')
    with zipfile.ZipFile(path) as source:
        members={name:source.read(name) for name in source.namelist()}
    with zipfile.ZipFile(temporary,'w',compression=codec,compresslevel=9) as dest:
        for name,data in members.items():dest.writestr(name,data)
    with zipfile.ZipFile(temporary) as verify:
        assert set(verify.namelist())==set(members)
        assert all(verify.read(name)==data for name,data in members.items())
    old=path.stat().st_size;temporary.replace(path)
    return dict(before_bytes=old,after_bytes=path.stat().st_size,npy_payload_bitwise_equal=True)


def main():
    import shutil
    root=Path(__file__).resolve().parents[2];report=root/'simulation/training_results/gemini2_contact_refinement_v1_20261114';report.mkdir(exist_ok=True)
    prior=json.loads((root/'simulation/training_results/gemini2_side_recovery_v2_20261114/clock_2ms_A/result.json').read_text(encoding='utf8'))
    raw=Path(prior['raw_directory']);rows=[]
    for index in [0,400,700,1000]:
        original=raw/'packets'/f'{index:05d}.npz'
        for name,codec in [('lzma',zipfile.ZIP_LZMA),('bzip2',zipfile.ZIP_BZIP2)]:
            path=report/f'codec_sample_{index}_{name}.npz';shutil.copy2(original,path);start=time.perf_counter();result=repack(path,codec)
            rows.append(dict(sequence=index,codec=name,seconds=time.perf_counter()-start,**result))
    (report/'archive_codec_check.json').write_text(json.dumps(dict(checks=rows,scope='archive compatibility only, not new sensor data or new tasks'),indent=2),encoding='utf8')
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
