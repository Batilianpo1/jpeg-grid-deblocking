"""Offline analysis of frozen tables. Only NumPy and the Python standard library."""
import argparse, csv, json, os
from pathlib import Path
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
from diagnostics import build as build_diagnostics

ROOT=Path(__file__).resolve().parent
N=64
I=np.arange(N)
SEED=7727
PHASES=[(i//8,i%8) for i in I]
BOOT=np.random.default_rng(SEED).integers(0,64,(10000,64))

def read(root,file):
    with (root/(file+'.csv')).open(newline='') as h:
        return list(csv.DictReader(h))

def save(path,rows):
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def phase(r,tag='p'):
    k=tuple(int(r[tag+t]) for t in 'yx')
    assert k in PHASES
    return 8*k[0]+k[1]

def matrices(root,q):
    """Rows index true phase, columns index padding phase. Do not assume CSV order."""
    g=sorted((r for r in read(root,'sweep_grid') if int(r['q'])==q),key=phase)
    assert [phase(r) for r in g]==list(I) and len({r['image'] for r in g})==64
    raw=read(root,f'sweep_dr_{q}')
    assert len(raw)==4096
    mats={k:np.full((64,64),np.nan) for k in ('psnr','p32')}
    for r in raw:
        i,j=phase(r),phase(r,'a')
        assert all(r[k]==g[i][k] for k in 'dataset image k q x y py px'.split())
        assert r['model']=='dr' and phase(r,'d')==phase(g[i],'dct')
        assert r['method']==f'r{j//8}{j%8}'
        assert i==8*(int(r['y'])%8)+int(r['x'])%8
        for k,m in mats.items():
            assert np.isnan(m[i,j]),'duplicate placement'
            m[i,j]=float(r[k])
    assert all(np.isfinite(m).all() for m in mats.values())
    return g,mats

def reindex(m):
    return np.vstack([np.roll(row.reshape(8,8),(-(i//8),-(i%8)),(0,1)).ravel()
                      for i,row in enumerate(m)])

def bounds(x):
    draws=x[BOOT].mean(1)
    return tuple(np.quantile(draws,[.025,.975]))

def fit_patterns(m,q,metric):
    """Descriptive and leave-one-image-out spatial models, without scores as input features."""
    u,v=np.indices((8,8)).reshape(2,64)
    u,v=np.minimum(u,8-u),np.minimum(v,8-v)
    y=m-m.mean(1,keepdims=True)
    # Predict the entire centered response from the other 63 images.
    loo=(y.sum(0)-y)/63.
    rows=[]
    labels={'L1':u+v,'L2_squared':u*u+v*v,'count':(u>0).astype(int)+(v>0),
            'axes':2*(u>0)+(v>0),'all':I}
    for name,l in labels.items():
        pred=np.column_stack([loo[:,l==j].mean(1) for j in l])
        error=np.sum((pred-y)**2)
        rows.append(dict(q=q,metric=metric,model=name,cells=len(set(l)),R2=1-error/np.sum(y*y),
                         RMSE=np.sqrt(error/y.size)))
    return rows

def run(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    results=[]; details=[]; comparisons=[]; response=[]; regression=[]; detectors=[]; pilots=[]
    seen={}
    axis_cases=[]
    for q in [20,80]:
        g,mats=matrices(root,q)
        assert q==20 or [(r['image'],r['x'],r['y']) for r in g]==seen['pairs']
        seen['pairs']=[(r['image'],r['x'],r['y']) for r in g]
        for metric,m in mats.items():
            a=m.diagonal()
            r=reindex(m)
            np.testing.assert_array_equal(a,r[:,0])
            z=m[:,0]
            jpeg=np.array([float(row['jpeg' if metric=='psnr' else 'jpeg32']) for row in g])
            best=m.max(1)
            second=r[:,1:].max(1)
            fixed=int(m.mean(0).argmax())
            delta=a-z
            u,v=np.indices((8,8)).reshape(2,64)
            cost=a[:,None]-r
            yerr=cost[:,(u>0)&(v==0)].mean(1)
            xerr=cost[:,(u==0)&(v>0)].mean(1)
            both=cost[:,(u>0)&(v>0)].mean(1)
            choices={k:np.array([phase(o,k) for o in g]) for k in ['raw','clip','dct']}
            assert np.allclose(cost[:,1:].mean(1),(7*yerr+7*xerr+49*both)/63)
            stats=dict(q=q,metric=metric,n=len(g),jpeg=jpeg.mean(),center=z.mean(),
                       uniform=m.mean(),fixed_max=m[:,fixed].mean(),fixed_y=fixed//8,fixed_x=fixed%8,
                       aligned=a.mean(),oracle=best.mean(),
                       unique_top=int((a>second).sum()),min_margin=np.min(a-second),
                       median_margin=np.median(a-second),wins=int((delta>0).sum()),
                       ties=int((delta==0).sum()),min_gain=delta.min(),max_gain=delta.max(),
                       above1=int((delta>=1).sum()),aligned_hurts_vs_jpeg=int((a<jpeg).sum()),
                       center_hurts_vs_jpeg=int((z<jpeg).sum()))
            results.append(stats)
            series={'gain':delta,'over_63':cost[:,1:].mean(1),'over_all':a-m.mean(1),
                    'y_only':yerr,'x_only':xerr,'one_axis':(xerr+yerr)/2,
                    'two_axes':both,'subadditivity':xerr+yerr-both,
                    'over_jpeg':a-jpeg}
            for k,idx in choices.items():
                pred=m[I,idx]
                if metric=='psnr':
                    wrong=(idx//8!=I//8).astype(int)+(idx%8!=I%8)
                    for count in range(3):
                        changes=(pred-z)[wrong==count]
                        if len(changes):
                            axis_cases.append(dict(q=q,method=k,wrong_axes=count,n=len(changes),
                                wins=int((changes>0).sum()),ties=int((changes==0).sum()),
                                losses=int((changes<0).sum()),gain=changes.mean()))
                details.append(dict(q=q,metric=metric,method=k,correct=int((idx==I).sum()),
                                    score=pred.mean(),gain=(pred-z).mean(),regret=(a-pred).mean(),
                                    worse=int((pred<z).sum()),ties=int((pred==z).sum()),
                                    wins=int((pred>z).sum()),max_loss=(a-pred).max()))
                series['gain_'+k]=pred-z
            for name,x in series.items():
                lo,hi=bounds(x)
                comparisons.append(dict(q=q,metric=metric,name=name,mean=x.mean(),lo=lo,hi=hi,median=np.median(x)))
            for j in I:
                response.append(dict(q=q,metric=metric,dy=j//8,dx=j%8,
                                     mean=r[:,j].mean(),loss=cost[:,j].mean(),fixed_mean=m[:,j].mean()))
            regression.extend(fit_patterns(r,q,metric))
            if metric=='psnr':
                seen[q]=delta
                save(dest/f'pairs_{q}.csv',[dict(image=g[i]['image'],phase_y=i//8,phase_x=i%8,
                          centered=z[i],aligned=a[i],gain=delta[i],next_best=second[i],
                          raw=m[i,choices['raw'][i]],clip=m[i,choices['clip'][i]],dct=m[i,choices['dct'][i]])
                          for i in I])
    x=seen[20]-seen[80]
    lo,hi=bounds(x)
    comparisons.append(dict(q='20-80',metric='psnr',name='gain_difference',mean=x.mean(),
                             lo=lo,hi=hi,median=np.median(x)))
    for suite,size in [('development',1920),('main',1940),('control',485),('sweep',128)]:
        rows=read(root,suite+'_grid')
        assert len(rows)==size
        assert len({(r['dataset'],r['image'],r['q'],r['y'],r['x']) for r in rows})==size
        assert all(phase(r)==int(r['y'])%8*8+int(r['x'])%8 for r in rows)
        for ds,q in sorted({(o['dataset'],int(o['q'])) for o in rows}):
            g=[o for o in rows if int(o['q'])==q and o['dataset']==ds]
            acc={k:sum(phase(o,k)==phase(o) for o in g) for k in ['raw','clip','dct']}
            detectors.append(dict(suite=suite,dataset=ds,q=q,count=len(g),**acc))
    for name in ['dr','fb','fb_fixed','double','dn']:
        rows=read(root,'pilot_'+name)
        assert len(rows)==20
        mats=[]
        for p in ['fp32','fp16']:
            m=np.array([[float(r['psnr']) for r in rows if r['precision']==p and int(r['aligned'])==j]
                        for j in (0,1)])
            assert m.shape==(2,5)
            mats.append(m)
        pilots.append(dict(model=name,base32=mats[0][0].mean(),aligned32=mats[0][1].mean(),
                        gain32=(mats[0][1]-mats[0][0]).mean(),base16=mats[1][0].mean(),
                        aligned16=mats[1][1].mean(),max_error=abs(mats[0]-mats[1]).max()))
    for k,v in dict(summary=results,comparisons=comparisons,selection=details,landscape=response,axis_cases=axis_cases,
                    structure=regression,detectors=detectors,pilots=pilots).items():
        save(dest/(k+'.csv'),v)
    paper=[]
    for row in results+comparisons:
        for k,v in row.items():
            if k in ('q','metric','name'):
                continue
            paper.append(dict(q=row['q'],metric=row['metric'],contrast=row.get('name','summary'),
                              field=k,value=f'{v:.3f}' if isinstance(v,float) else str(v)))
    save(dest/'rounded.csv',paper)
    for d in build_diagnostics(root, dest):
        base=next(row for row in regression if row['q']==d['q'] and
                  row['metric']=='psnr' and row['model']=='all')
        np.testing.assert_allclose(base['R2'],d['relative_R2'],rtol=0,atol=1e-11)
    print('Verified both 64 x 64 sweeps, input pairings, detector files and five development configurations.')
    for row in results:
        print(row['q'],row['metric'],row['unique_top'],'unique maxima at the true origin')
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'analysis')
    a=p.parse_args()
    run(a.results,a.out)
