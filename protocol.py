"""Deterministic image, location and phase selection. No network outputs used."""
import itertools
from pathlib import Path
import numpy as np
import cv2
from grid import compress, crop_at

SETS = ('live1','bsd68')
COUNTS = dict(live1=29, bsd68=68, classic5=5)
QUALITIES = (10,20,40,80,95)
S = 192
CENTERS = ((.3,.3),(.3,.7),(.7,.3),(.7,.7))
PHASES = list(itertools.product(range(8), repeat=2))
SEED = 202604

def sources(cache, dataset):
    paths = sorted((Path(cache)/'data'/dataset).glob('*'))
    paths = [p for p in paths if p.suffix.lower() in ['.png','.bmp']]
    if len(paths)!=COUNTS[dataset]:
        raise RuntimeError(f'Check {dataset} with prepare.py')
    return paths

def plan(cache, suite):
    """Yield source, location ID, offset, size, center for the specified suite."""
    if suite == 'pilot':
        for i,p in enumerate(sources(cache,'classic5')):
            yield p,0,[(1,3),(3,5),(5,0),(6,7),(4,4)][i],S,(.5,.5)
    elif suite == 'sweep':
        # 64 distinct BSD68 scenes, one for each true crop phase, scrambled.
        rng = np.random.default_rng(SEED+91)
        images = rng.permutation(sources(cache,'bsd68'))[:64]
        for p, phase in zip(images,PHASES):
            yield p,0,phase,S,(.5,.5)
    elif suite == 'control':
        # Deliberately aligned crops on all test scenes
        for ds in SETS:
            for p in sources(cache,ds):
                yield p,0,(0,0),S,(.5,.5)
    else:
        assert suite == 'main'
        for j,ds in enumerate(SETS):
            rng = np.random.default_rng(SEED+j)
            images = sources(cache,ds)
            count = len(images)*len(CENTERS)
            seq = np.concatenate([rng.permutation(64) for _ in range((count+63)//64)])
            for i,p in enumerate(images):
                for k,center in enumerate(CENTERS):
                    yield p,k,PHASES[seq[4*i+k]],S,center

def examples(cache, suite, q, limit=None):
    last = None
    for i,(p,k,phase,size,center) in enumerate(plan(cache,suite)):
        if limit and i>=limit:
            break
        if p != last:
            gt = cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
            assert gt is not None
            decoded = compress(gt,q)
            last = p
        clean, (y,x) = crop_at(gt,phase,size,center)
        patch = decoded[y:y+size,x:x+size]
        assert (y%8,x%8) == phase
        meta = dict(dataset=p.parent.name,image=p.name,k=k,q=q,y=y,x=x,py=phase[0],px=phase[1])
        yield meta,patch,clean
