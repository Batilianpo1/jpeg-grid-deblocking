"""Development smoke test and precision check. Only Classic5 is involved."""
import argparse
import time
import csv
from pathlib import Path
import numpy as np
import torch
from prepare import ROOT
from networks import Restorer, freeze
from protocol import examples
from grid import place, psnr

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--cache',type=Path,default=ROOT/'cache')
    a.add_argument('--out',type=Path,default=ROOT/'runs')
    a.add_argument('--models',nargs='+',default=['fb','fb_fixed','dr','dn','double'])
    a.add_argument('--device',choices=['cpu','cuda'],required=True,help='Choose explicitly on a stable host.')
    args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    freeze()
    print(torch.__version__,args.device,flush=True)
    if args.device=='cuda':
        print(torch.cuda.get_device_name(),torch.backends.cudnn.version(),flush=True)
    cases=list(examples(args.cache,'pilot',20))
    data=[(m,x,y,place(x,p),j) for m,x,y in cases for j,p in enumerate([(0,0),(m['py'],m['px'])])]
    for name in args.models:
        rows=[]
        for precision in (['fp32','fp16'] if args.device=='cuda' else ['fp32']):
            model=Restorer(name,args.cache,args.device,precision)
            images=[v[3][0] for v in data]
            outputs,preds=model.infer(images,20)
            start=time.perf_counter()
            reps=5 if args.device=='cuda' else 1
            for _ in range(reps):
                model.infer(images,20)
            ms=1e3*(time.perf_counter()-start)/(reps*len(images))
            for (m,_,y,(_,sl),j),res,pred in zip(data,outputs,preds):
                rows.append(dict(model=name,precision=precision,image=m['image'],aligned=j,
                                 psnr=psnr(res[sl],y),qhat=pred,batch_ms_per_patch=ms))
            print(name,precision,round(ms,2),'ms per patch',np.round(np.array([r['psnr'] for r in rows[-10:]]).reshape(-1,2),3),flush=True)
            del model
        with (args.out/('pilot_'+name+'.csv')).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
