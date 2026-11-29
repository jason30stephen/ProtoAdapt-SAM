"""Compare the release against a pre-cleanup checkout under the confirmed protocol.

Usage: python tests/compare_reference.py --reference /path/to/reference/checkout
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from fixtures import make_data


def compare(reference: Path):
    root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as directory:
        work=Path(directory)
        make_data(work/'fixture')
        for name, checkout in (('reference',reference),('release',root)):
            subprocess.run([
                sys.executable,'-B',str(root/'tests/reference_worker.py'),
                '--checkout',str(checkout),'--fixture',str(work/'fixture'),
                '--output',str(work/f'{name}.pt'),
            ],check=True)
        a=torch.load(work/'reference.pt',weights_only=True)
        b=torch.load(work/'release.pt',weights_only=True)
        tensors=0
        def check(a,b,path='root'):
            nonlocal tensors
            if isinstance(a,torch.Tensor):
                tensors+=1
                torch.testing.assert_close(a,b,rtol=0,atol=0,msg=lambda msg:f'{path}: {msg}')
            elif isinstance(a,dict):
                assert set(a)==set(b),f'{path}: dictionary keys differ'
                for k in a:check(a[k],b[k],f'{path}/{k}')
            elif isinstance(a,(list,tuple)):
                assert len(a)==len(b),f'{path}: lengths differ'
                for i,(x,y) in enumerate(zip(a,b)):check(x,y,f'{path}/{i}')
            else:
                assert a==b,f'{path}: {a!r} != {b!r}'
        check(a,b)
        print(f'Exact equality: {tensors} tensor pairs, 18 iSAID dataset configurations, 1/5-shot eval/train forward and gradients.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    compare(args.reference.resolve())
