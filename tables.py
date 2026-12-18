"""Generate all six table bodies used by the paper. Python standard library only."""
from pathlib import Path
import argparse,csv
ROOT=Path(__file__).resolve().parent

def build(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    def read(name):
        with (src/(name+'.csv')).open(newline='') as f:
            return list(csv.DictReader(f))
    def write(name,lines):
        (dest/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    def num(x):
        return f'{float(x):.3f}'
    def row(*items):
        return ' & '.join(map(str,items))+r'\\'
    sep=r'\midrule'
    cmp={(r['q'],r['metric'],r['name']):r for r in read('comparisons')}
    lines=[]
    for r in sorted(read('summary'),key=lambda r:(r['metric']!='psnr',int(r['q']))):
        q,m=r['q'],r['metric']
        c=cmp[q,m,'gain']
        label='Full crop' if m=='psnr' else 'Interior'
        if q=='20' and m=='p32':
            lines.append(sep)
        gain='$+'+num(c['mean'])+'$ ['+num(c['lo'])+', '+num(c['hi'])+']'
        lines.append(row(label,q,*[num(r[k]) for k in ('jpeg','center','uniform','fixed_max')],
                         r'\textbf{'+num(r['aligned'])+'}',gain,r['unique_top']+'/'+r['n']))
    write('main',lines)
    lines=[]
    for key,label,n in [('y_only','Row only',7),('x_only','Column only',7),
                        ('one_axis','Exactly one',14),('two_axes','Both',49),
                        ('subadditivity','Shortfall from addition','')]:
        if n=='': lines.append(sep)
        lines.append(row(label,n,*[num(cmp[q,'psnr',key]['mean']) for q in ['20','80']]))
    write('axes',lines)
    lines=[]
    structure={(x['q'],x['model']):x for x in read('structure') if x['metric']=='psnr'}
    diagnostics={x['q']:x for x in read('diagnostics')}
    lines.append(row('Absolute placement',64,
                     *['$'+num(diagnostics[q]['absolute_R2'])+'$' for q in ['20','80']]))
    for key,label in [('L1','Manhattan distance'),('count','Number of wrong axes'),
                      ('axes','Which axes are wrong'),('L2_squared','Squared Euclidean distance'),
                      ('all','Relative offset')]:
        lines.append(row(label,structure['20',key]['cells'],*[num(structure[q,key]['R2']) for q in ['20','80']]))
    write('shape',lines)
    lines=[]
    grid=read('detectors')
    for suite,ds,label in [('main','live1','LIVE1'),('main','bsd68','BSD68'),
                           ('control',None,'Aligned'),('development','classic5','Classic5')]:
        if lines: lines.append(sep)
        group=[r for r in grid if r['suite']==suite and (not ds or r['dataset']==ds)]
        for q in sorted({int(r['q']) for r in group}):
            lines.append(row(label,q,*[sum(int(r[k]) for r in group if int(r['q'])==q)
                                        for k in ('count','raw','clip','dct')]))
            label=''
    write('localization',lines)
    lines=[]
    sel={(r['q'],r['method']):r for r in read('selection') if r['metric']=='psnr'}
    for q,key,label in [('20','dct','All three'),('80','raw','Edge'),('80','clip','Clipped'),('80','dct','DCT')]:
        x=sel[q,key]
        if q=='20':
            assert all(sel[q,k]['score']==x['score'] and sel[q,k]['correct']=='64' for k in ('raw','clip','dct'))
        lines.append(row(label,q,x['correct'],num(x['score']),num(x['gain']),x['worse']))
    write('selection',lines)
    labels=dict(dr='DRUNet',fb='FBCNN blind',fb_fixed='FBCNN fixed',double='FBCNN double',dn='DnCNN-3')
    write('pilot',[row(labels[x['model']],*[num(x[k]) for k in ('base32','aligned32','base16','aligned16')])
                   for x in read('pilots')])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,default=ROOT/'analysis')
    p.add_argument('--out',type=Path,default=ROOT/'tables')
    a=p.parse_args()
    build(a.analysis,a.out)
