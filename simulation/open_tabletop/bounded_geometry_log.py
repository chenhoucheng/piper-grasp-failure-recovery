"""Bound native geometry memory and consolidate verified shards as standard NPZ."""
from pathlib import Path
import hashlib,io,json,shutil,zipfile
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def read_npy_header(stream):
    version=np.lib.format.read_magic(stream)
    if version==(1,0):return np.lib.format.read_array_header_1_0(stream)
    if version==(2,0):return np.lib.format.read_array_header_2_0(stream)
    raise ValueError('unsupported NPY version '+repr(version))


def iter_geometry(path,rows=8192):
    """Read values.npy in bounded chunks; do not load a full native trajectory."""
    with zipfile.ZipFile(path) as z:
        with z.open('columns.npy') as f:columns=np.load(io.BytesIO(f.read()),allow_pickle=False).tolist()
        with z.open('values.npy') as f:
            shape,fortran,dtype=read_npy_header(f);assert len(shape)==2 and not fortran and dtype==np.dtype('<f8') and len(columns)==shape[1]
            left=shape[0]
            while left:
                n=min(rows,left);need=n*shape[1]*dtype.itemsize;chunks=[];got=0
                while got<need:
                    b=f.read(need-got)
                    if not b:raise ValueError('truncated native array')
                    chunks.append(b);got+=len(b)
                value=np.frombuffer(b''.join(chunks),dtype=dtype).reshape(n,shape[1]);yield columns,value;left-=n
            assert not f.read(1)


class BoundedGeometryLog:
    def __init__(self,output,columns,chunk_rows=8192,reserve_bytes=1_350_000_000,shard_cap_bytes=1_000_000_000):
        self.output=Path(output).resolve();self.temp=self.output/'geometry_shards';self.temp.mkdir()
        self.columns=list(columns);self.chunk_rows=chunk_rows;self.buffer=np.empty((chunk_rows,len(columns)),dtype='<f8')
        self.fill=0;self.count=0;self.shards=[];self.digest=hashlib.sha256();self.reserve=reserve_bytes;self.shard_cap=shard_cap_bytes;self.closed=False
        self.peak_buffer_rows=0
    def __len__(self):return self.count
    def append(self,row):
        assert not self.closed;self.buffer[self.fill]=row;self.fill+=1;self.count+=1;self.peak_buffer_rows=max(self.peak_buffer_rows,self.fill)
        if self.fill==self.chunk_rows:self.flush()
    def flush(self):
        if not self.fill:return
        assert shutil.disk_usage(self.output).free>=self.reserve
        f=self.temp/f'{len(self.shards):06d}.npz';value=self.buffer[:self.fill]
        digest=hashlib.sha256(value.tobytes()).hexdigest();self.digest.update(value.tobytes());np.savez_compressed(f,values=value)
        self.shards.append(dict(name=f.name,rows=self.fill,bytes=f.stat().st_size,archive_sha256=sha(f),value_sha256=digest))
        self.fill=0
        assert sum(x['bytes'] for x in self.shards)<=self.shard_cap,'NATIVE_SHARD_CAP_EXCEEDED'
    def __array__(self,*args,**kwargs):raise RuntimeError('FULL_NATIVE_ARRAY_MATERIALIZATION_FORBIDDEN')
    def finalize(self,target):
        target=Path(target).resolve();assert target.parent==self.output and not target.exists() and not self.closed
        self.flush();raw_digest=self.digest.hexdigest()
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,allowZip64=True,compresslevel=6) as z:
            with z.open('values.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array_header_2_0(stream,dict(descr=np.dtype('<f8').str,fortran_order=False,shape=(self.count,len(self.columns))))
                for item in self.shards:
                    path=self.temp/item['name'];assert sha(path)==item['archive_sha256']
                    with np.load(path,allow_pickle=False) as f:value=f['values']
                    payload=value.tobytes();assert value.shape==(item['rows'],len(self.columns)) and hashlib.sha256(payload).hexdigest()==item['value_sha256'];stream.write(payload)
            b=io.BytesIO();np.save(b,np.asarray(self.columns),allow_pickle=False);z.writestr('columns.npy',b.getvalue())
        # Independent bounded decode of the final public format before unlinking own intermediates.
        verify=hashlib.sha256();rows=0
        for columns,values in iter_geometry(target,self.chunk_rows):assert columns==self.columns;verify.update(values.tobytes());rows+=len(values)
        assert rows==self.count and verify.hexdigest()==raw_digest
        receipt=dict(samples=self.count,columns=len(self.columns),chunk_rows=self.chunk_rows,peak_buffer_rows=self.peak_buffer_rows,
            primary_buffer_bytes=self.buffer.nbytes,all_rows_payload_sha256=raw_digest,final_archive_sha256=sha(target),
            final_archive_bytes=target.stat().st_size,shards=self.shards,shard_bytes=sum(x['bytes'] for x in self.shards),
            consolidation_payload_verified=True,intermediate_unlink_after_verification=True,full_array_materialized=False)
        # Exact known files only; all paths resolved inside this new logger's owned directory.
        for item in self.shards:
            f=(self.temp/item['name']).resolve();assert self.output in f.parents and f.parent==self.temp and sha(f)==item['archive_sha256'];f.unlink()
        receipt['remaining_shard_files']=len(list(self.temp.iterdir()));assert receipt['remaining_shard_files']==0
        self.closed=True;(self.output/'bounded_geometry_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8');return receipt


def synthetic_checks(root):
    root=Path(root);root.mkdir();cols=['a','b','c'];writer=BoundedGeometryLog(root,cols,chunk_rows=3,reserve_bytes=0,shard_cap_bytes=1_000_000)
    rows=np.arange(33,dtype='<f8').reshape(11,3)/7
    for row in rows:writer.append(row)
    assert len(writer)==11 and writer.fill==2 and len(writer.shards)==3
    try:np.asarray(writer)
    except RuntimeError:pass
    else:raise AssertionError('whole-array coercion accepted')
    receipt=writer.finalize(root/'private_step_geometry.npz')
    with np.load(root/'private_step_geometry.npz') as z:assert np.array_equal(z['values'],rows) and z['columns'].tolist()==cols
    assert receipt['peak_buffer_rows']==3 and receipt['remaining_shard_files']==0
    reconstructed=np.concatenate([x for _,x in iter_geometry(root/'private_step_geometry.npz',2)]);assert np.array_equal(reconstructed,rows)
    return dict(all_passed=True,contracts=['tail_chunk_not_lost','whole_array_coercion_rejected','standard_npz_payload_bitwise_roundtrip','bounded_reader_crosses_arbitrary_chunk_boundaries','verified_owned_intermediates_removed','peak_primary_buffer_rows_bounded'],count=6,new_visual_trials=0)
