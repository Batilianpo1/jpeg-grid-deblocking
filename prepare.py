"""Download pinned inputs only. Run with Python 3.10+. No archive code is executed."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
FB = 'https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/'
KA = 'https://github.com/cszn/KAIR/releases/download/v1.0/'
WEIGHTS = {
    'fb': ('fbcnn_gray.pth', FB, '7beec25b883a6c3bd7d103429b78a2371f7e85c1f5261a6e2e5d0702d9e9f977'),
    'dr': ('drunet_deblocking_grayscale.pth', KA, 'af02bf265478dcc5cdbd8c92743599df0c8eea27aa5e9a0a9bd8d1387619a411'),
    'dn': ('dncnn3.pth', KA, 'cef4b4672a121b196a0525453b7091dc457a24b673105b38d623299f06fcc728'),
    'double': ('fbcnn_gray_double.pth', FB, '4444b8b2393649a4acd5d8730410ec3106d15b6e262a49081e4e87b44cfa5cea'),
}

def check(path, digest):
    if not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest() == digest

def fetch(url, path, digest=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.part')
    for i in range(5):
        try:
            print('Downloading', url, flush=True)
            with urlopen(Request(url,headers={'User-Agent':'jpeg-crop-study/1'}), timeout=120) as r:
                with temp.open('wb') as f:
                    shutil.copyfileobj(r,f,1024**2)
                if r.headers.get('Content-Length') and temp.stat().st_size != int(r.headers['Content-Length']):
                    raise IOError('Incomplete response')
            if digest and not check(temp,digest):
                raise ValueError('SHA-256 mismatch for '+path.name)
            temp.replace(path)
            return
        except OSError:
            if i == 4:
                raise
            time.sleep(2**i)

def prepare(cache, models, offline=False):
    records = json.loads((ROOT/'datasets.json').read_text())
    files = 0
    for repo, spec in records.items():
        todo = {name:entry for name,entry in spec['files'].items()
                if not check(cache/'data'/name, entry['sha256'])}
        files += len(spec['files'])
        if not todo:
            continue
        if offline:
            raise IOError(f'{len(todo)} images missing or mismatched from {repo}')
        archive = cache/(repo.split('/')[-1]+'.zip')
        fetch(f"https://codeload.github.com/{repo}/zip/{spec['commit']}",archive)
        with ZipFile(archive) as z:
            for name, entry in todo.items():
                path = cache/'data'/name
                image = z.read(entry['member'])
                if hashlib.sha256(image).hexdigest() != entry['sha256']:
                    raise ValueError('Mismatched input: '+name)
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(image)
    for k in models:
        filename, base, digest = WEIGHTS[k]
        path = cache/'weights'/filename
        if not check(path,digest):
            if offline:
                raise IOError('Missing or mismatched '+filename)
            fetch(base+filename,path,digest)
    print('Verified SHA-256 for',files,'images and',len(models),'checkpoints.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=ROOT/'cache')
    parser.add_argument('--models',nargs='*',default=list(WEIGHTS),choices=list(WEIGHTS))
    parser.add_argument('--offline',action='store_true',help='Only verify local data')
    args=parser.parse_args()
    prepare(args.cache,args.models,args.offline)
