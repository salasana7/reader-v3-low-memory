"""Run the Chens' Reader V3 on a patch of a local Zarr surface volume and save raw scores."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time
import types
import numpy as np
import torch
import zarr
from slab import use_depth_slabs


def load_reader(checkpoint, source, planes, rows=None):
    if source:
        source=source.resolve()
        if not (source/'ink_detection/models/model.py').is_file() or not (source/'models/build').is_dir():
            raise ValueError('Expected the vesuvius/src/vesuvius directory of a Villa checkout.')
        package=types.ModuleType('vesuvius')
        package.__path__=[str(source)]
        sys.modules['vesuvius']=package
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')
    config=InkConfig.from_mapping(state['config'])
    with torch.device('meta'):
        reader=make_model(config)
    reader.load_state_dict(state['model'],strict=True,assign=True)
    reader.eval()
    return use_depth_slabs(reader, planes, rows) if planes else reader


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('array',type=Path,help='A Zarr array, e.g. a local OME-Zarr group followed by /0')
    parser.add_argument('output',type=Path,help='Output .npy path for the 384 × 384 float32 score map')
    parser.add_argument('--origin',type=int,nargs=3,metavar=('Z','Y','X'),required=True)
    parser.add_argument('--planes',type=int,choices=[0,2],default=2,help='2 for lower memory, 0 for stock execution')
    parser.add_argument('--rows', type=int, help='Rows per depth tile. Tested low-memory setting: 64 with --planes 2.')
    parser.add_argument('--villa-source',type=Path)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if args.output.suffix!='.npy' or args.threads<1:parser.error('Use a .npy output and positive thread count.')
    if args.rows is not None and (args.rows < 1 or not args.planes):
        parser.error('--rows requires positive rows and --planes 2.')
    torch.set_num_threads(args.threads)
    src=zarr.open_array(str(args.array),mode='r')
    size=(17,384,384)
    if len(src.shape)!=3 or any(a<0 or a+n>b for a,n,b in zip(args.origin,size,src.shape)):
        raise ValueError('ROI must lie within a three-dimensional Z,Y,X array.')
    raw=np.asarray(src[tuple(slice(a,a+n) for a,n in zip(args.origin,size))])
    if not np.isfinite(raw).all() or raw.min()==raw.max():raise ValueError('The selected CT patch has no usable contrast.')
    lo,hi=np.percentile(raw,[1,99]);q=np.clip(raw.astype('f4'),lo,hi)
    mid=np.median(q);mad=np.median(np.abs(q-mid))
    v=((q-mid)/(1.4826*mad or raw.std() or 1)).astype('f4')
    reader=load_reader(args.checkpoint,args.villa_source,args.planes,args.rows)
    with torch.inference_mode():
        start=time.monotonic()
        scores=reader(torch.from_numpy(v)[None,None])['ink']
        if isinstance(scores,(list,tuple)):scores=scores[0]
        result=np.ascontiguousarray(scores[0,0].numpy())
        elapsed=time.monotonic()-start
    assert result.shape==(384,384) and result.dtype==np.float32 and np.isfinite(result).all()
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes=int(rss if sys.platform=='darwin' else rss*1024) if sys.platform in ('darwin','linux') else None
    np.save(args.output,result,allow_pickle=False)
    record=dict(planes=args.planes,rows=args.rows,origin_zyx=args.origin,torch=torch.__version__,platform=platform.platform(),
                cpu_architecture=platform.machine(),threads=args.threads,peak_bytes=peak_bytes,inference_seconds=elapsed,
                input_min=int(raw.min()),input_max=int(raw.max()),input_shape=list(raw.shape),input_dtype=str(raw.dtype),
                input_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),output_shape=list(result.shape),
                output_sha256=hashlib.sha256(result.tobytes()).hexdigest())
    args.output.with_suffix('.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record))
if __name__=='__main__':main()
