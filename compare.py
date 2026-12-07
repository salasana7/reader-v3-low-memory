"""Require identical float32 maps and report the number of differing pixels."""
import argparse
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stock');parser.add_argument('revised')
    args=parser.parse_args()
    a,b=[np.load(path,allow_pickle=False) for path in (args.stock,args.revised)]
    if a.shape!=b.shape or a.dtype!=np.float32 or b.dtype!=np.float32:
        raise SystemExit('Shape or float32 dtype mismatch.')
    count=np.count_nonzero(a.view(np.uint32)!=b.view(np.uint32))
    print(f'{count} of {a.size} float32 predictions differ bit-for-bit.')
    if count:raise SystemExit(1)
if __name__=='__main__':main()
