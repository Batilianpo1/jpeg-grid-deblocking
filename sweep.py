"""Reproduce just the completed 64x64 DRUNet sweeps. See analyze.py for offline replay."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from prepare import ROOT, prepare

def run(args):
    import cv2
    import numpy as np
    import torch
    from grid import place, psnr, spectral
    from networks import Restorer, freeze
    from protocol import examples, PHASES
    if args.out.resolve() == (ROOT/'results').resolve():
        raise ValueError('Use a fresh output path to keep the measured files intact.')
    cv2.setNumThreads(1)
    freeze()
    prepare(args.cache,['dr'],True)
    args.out.mkdir(exist_ok=True,parents=True)
    model=Restorer('dr',args.cache,args.device,args.precision)
    env=dict(torch=str(torch.__version__),numpy=np.__version__,opencv=cv2.__version__,
             python=sys.version.split()[0],device=args.device,precision=args.precision,batch=args.batch)
    if args.device=='cuda':
        env.update(gpu=torch.cuda.get_device_name(),cudnn=torch.backends.cudnn.version())
    for q in (20,80):
        start=time.perf_counter()
        rows=[]
        for meta,patch,ref in examples(args.cache,'sweep',q):
            dy,dx=spectral(patch)
            # All placements are evaluated, independent of detector and target.
            for j in range(0,64,args.batch):
                phases=PHASES[j:j+args.batch]
                placements=[place(patch,p) for p in phases]
                ys,_=model.infer([ext for ext,_ in placements],q)
                for (a,b),(_,sl),y in zip(phases,placements,ys):
                    restored=y[sl]
                    rows.append(dict(**meta,model='dr',method=f'r{a}{b}',ay=a,ax=b,dy=dy,dx=dx,
                                     psnr=psnr(restored,ref),p32=psnr(restored,ref,32),qhat=None))
        path=args.out/f'sweep_dr_{q}.csv'
        assert len(rows)==4096
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        summary=dict(**env,file=path.name,rows=len(rows),seconds=round(time.perf_counter()-start,3),
                     params=sum(p.numel() for p in model.model.parameters()))
        with (args.out/'runtime.jsonl').open('a') as f:
            f.write(json.dumps(summary)+'\n')
        print(summary,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=ROOT/'cache')
    parser.add_argument('--out',type=Path,default=ROOT/'runs')
    parser.add_argument('--device',choices=['cpu','cuda'],required=True,help='Only run on a suitable, stable machine.')
    parser.add_argument('--batch',type=int,choices=(1,2,4,8),default=1)
    parser.add_argument('--precision',choices=('fp16','fp32'),default='fp32')
    run(parser.parse_args())
