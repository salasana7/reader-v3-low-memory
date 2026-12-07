"""Fetch a 384-square ROI in one public 9.362 µm surface-volume as a local Zarr."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,requests
BASE='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20260112000000-w043_2026011217/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/'
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dest',type=Path);args=p.parse_args();out=args.dest
    out.mkdir(parents=True,exist_ok=True);s=requests.Session()
    def get(key):
        r=s.get(BASE+key,timeout=60);r.raise_for_status();return r.content
    for key in ['.zgroup','.zattrs','0/.zarray']:
        data=get(key);f=out/key;f.parent.mkdir(exist_ok=True);f.write_bytes(data)
    m=json.loads((out/'0/.zarray').read_text()); print(m,flush=True)
    assert m['dimension_separator']=='/' and m['order']=='C'
    nz,ny,nx=m['shape'];dz,dy,dx=m['chunks'];sz=nz//2-8;sy=(ny//2)//dy*dy;sx=(nx//2)//dx*dx
    from itertools import product
    bounds=[(sz,sz+17,dz),(sy,sy+384,dy),(sx,sx+384,dx)]
    keys=['0/'+'/'.join(map(str,k)) for k in product(*(range(a//d,(b-1)//d+1) for a,b,d in bounds))]
    def chunk(key):
        f=out/key;f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            r=requests.get(BASE+key,timeout=60);r.raise_for_status();f.write_bytes(r.content)
        return key,hashlib.sha256(f.read_bytes()).hexdigest()
    with ThreadPoolExecutor(4) as pool:manifest=dict(pool.map(chunk,keys))
    (out.parent/(out.name+'-roi.json')).write_text(json.dumps(dict(source=BASE,origin=[sz,sy,sx],shape=[17,384,384],chunks=manifest),indent=2))
    print('origin:',sz,sy,sx,flush=True)
