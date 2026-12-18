"""Audit crop coordinates and test three grid estimators before any neural inference."""
import argparse
import csv
import time
from pathlib import Path
import cv2
import numpy as np
from grid import spectral, estimate, psnr, ssim, compress, crop_at
from protocol import examples, QUALITIES, PHASES, sources
from prepare import ROOT, prepare

def outputs(patch):
    return {'raw':estimate(patch,'raw'), 'clip':estimate(patch), 'dct':spectral(patch)}

def pilot(cache):
    for q in [10,20,40,80,90,95]:
        for p in sources(cache,'classic5'):
            decoded=compress(cv2.imread(str(p),0),q)
            for phase in PHASES:
                patch,(y,x)=crop_at(decoded,phase,160)
                yield dict(dataset='classic5',image=p.name,k=0,q=q,y=y,x=x,py=phase[0],px=phase[1]),patch,None

def generate(cache,suite):
    qs = (20,80) if suite=='sweep' else QUALITIES
    for q in qs:
        yield from examples(cache,suite,q)

def measure(cache, dest):
    cv2.setNumThreads(1)
    dest.mkdir(exist_ok=True,parents=True)
    for suite in ('development','main','sweep','control'):
        samples=pilot(cache) if suite=='development' else generate(cache,suite)
        rows=[]
        start=time.perf_counter()
        for meta,patch,clean in samples:
            row=dict(meta)
            for name,(y,x) in outputs(patch).items():
                row[name+'y'],row[name+'x']=y,x
            if clean is not None:
                row.update(jpeg=psnr(patch,clean), jpeg32=psnr(patch,clean,32), jssim=ssim(patch,clean))
            rows.append(row)
        with (dest/(suite+'_grid.csv')).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(suite,len(rows),round(time.perf_counter()-start,2),flush=True)
        for q in sorted({r['q'] for r in rows}):
            group=[r for r in rows if r['q']==q]
            print(q,len(group),[sum((r[k+'y'],r[k+'x'])==(r['py'],r['px']) for r in group)
                                     for k in ('raw','clip','dct')],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--cache',type=Path,default=ROOT/'cache')
    a.add_argument('--out',type=Path,default=ROOT/'runs')
    args=a.parse_args()
    prepare(args.cache,[],True)
    measure(args.cache,args.out)
