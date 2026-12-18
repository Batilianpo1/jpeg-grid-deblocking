"""Fast, dependency-free check of measured files. No network and no model loading."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from diagnostics import verify as verify_diagnostics
ROOT = Path(__file__).resolve().parent

def rows(path):
    with (ROOT/path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def ensure(cond, detail):
    if not cond:
        raise ValueError(detail)

def digest(path):
    # Normalize text line endings so Git autocrlf does not change the digest.
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def run():
    hashes=json.loads((ROOT/'measurements.sha256.json').read_text())
    ensure(len(hashes)==12,'Expected twelve measured files')
    for name, expected in hashes.items():
        ensure(expected==digest(ROOT/'results'/name),'Changed file: '+name)
    print('All 12 measured files match the supplied hashes.')
    summary=rows('analysis/summary.csv')
    comparisons=rows('analysis/comparisons.csv')
    grid=rows('results/sweep_grid.csv')
    pairs=[]
    for q in ['20','80']:
        table=rows(f'results/sweep_dr_{q}.csv')
        ensure(len(table)==4096,'Sweep length')
        group={}
        for r in table:
            row,col=int(r['y']),int(r['x'])
            i=(r['image'],row,col)
            p=(row%8,col%8)
            ensure((int(r['py']),int(r['px']))==p and r['q']==q,'Phase or quality mismatch')
            ensure((int(r['dy']),int(r['dx']))==p,'DCT mismatch')
            a=(int(r['ay']),int(r['ax']))
            d=group.setdefault(i,{})
            ensure(a not in d,'Duplicate placement')
            d[a]=r
        ensure(len(group)==64 and len({i[0] for i in group})==64,'Need 64 distinct scenes')
        phases={(y,x) for y in range(8) for x in range(8)}
        ensure({(y%8,x%8) for _,y,x in group}==phases,'Not phase-balanced')
        ensure(all(set(d)==phases for d in group.values()),'Incomplete grid')
        pairs.append(set(group))
        detections={r['image']:r for r in grid if r['q']==q}
        for key in ['psnr','p32']:
            gains=[]
            for (name,y,x),d in group.items():
                p=(y%8,x%8)
                scores={a:float(row[key]) for a,row in d.items()}
                ensure(all(math.isfinite(s) for s in scores.values()),'Invalid score')
                ensure(all(scores[p]>scores[a] for a in phases if a!=p),'Non-unique maximum')
                g=detections[name]
                ensure((int(g['dcty']),int(g['dctx']))==p,'Detector did not recover phase')
                gains.append(scores[p]-scores[0,0])
            r=next(t for t in comparisons if t['q']==q and t['metric']==key and t['name']=='gain')
            ensure(math.isclose(mean(gains),float(r['mean']),abs_tol=1e-10),'Mean differs')
            ensure(sum(g>0 for g in gains)==63 and gains.count(0.)==1,'Unexpected ties')
            v=next(t for t in summary if t['q']==q and t['metric']==key)
            ensure(int(v['unique_top'])==64,'Summary mismatch')
            print(f"Q{q} {key:4s}  64/64 strict maxima, 63 wins and one tie vs center, gain {mean(gains):.3f} dB")
    ensure(pairs[0]==pairs[1],'Different images or crops between qualities')
    main=rows('results/main_grid.csv')
    ensure(len(main)==1940 and len({(r['dataset'],r['image']) for r in main})==97,'Detector counts')
    ensure(all((int(r['y'])%8,int(r['x'])%8)==(int(r['dcty']),int(r['dctx'])) for r in main),'Detector discrepancies')
    print('1,940 detector cases from 97 reference images.')
    verify_diagnostics(ROOT)
    print('All checks passed.')

if __name__=='__main__':
    run()
