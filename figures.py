"""Static vector graphics for the paper. No neural framework or downloads."""
from pathlib import Path
import os, csv, argparse
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT=Path(__file__).resolve().parent
NAVY='#15314a'
TEAL='#006f70'
WARM='#bc4c20'
BLACK='#152532'
GRAY='#526370'
LIGHT='#e0e7ec'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
                    'axes.titlesize':8.5,'axes.titleweight':'bold','axes.linewidth':.65,
                    'text.color':BLACK,'axes.labelcolor':BLACK,'axes.edgecolor':GRAY,
                    'xtick.color':BLACK,'ytick.color':BLACK,'pdf.fonttype':42,
                    'xtick.labelsize':7.2,'ytick.labelsize':7.2,'lines.linewidth':1.35,
                    'xtick.major.size':2.4,'ytick.major.size':2.4})

def rows(src,key):
    with (src/(key+'.csv')).open() as f:
        return list(csv.DictReader(f))

def out(fig,dest,name):
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.02,
                metadata={'Creator':'Offline plotting script','CreationDate':None})
    plt.close(fig)

def landscapes(src,dest):
    data=rows(src,'landscape')
    fig=plt.figure(figsize=(3.28,1.95))
    cmap=LinearSegmentedColormap.from_list('scale',['#fff9e4','#f7cc79','#e78849','#ad4836','#652942','#321e3e'])
    for k,q in enumerate([20,80]):
        ax=fig.add_axes([.103+.44*k,.285,.38,.64])
        a=np.array([float(t['loss']) for t in data if t['metric']=='psnr' and int(t['q'])==q]).reshape(8,8)
        a=np.roll(a,(4,4),(0,1))
        im=ax.imshow(a,cmap=cmap,vmin=0,vmax=.75,interpolation='nearest')
        ax.add_patch(Rectangle((3.5,3.5),1,1,fill=False,ec='#009e96',lw=1.25))
        ax.set_xticks(range(0,8,2),[-4,-2,0,2])
        ax.set_yticks(range(0,8,2),[-4,-2,0,2] if k==0 else [])
        ax.tick_params(pad=1.5)
        ax.set_title(f'Q{q}',pad=3)
        if k==0: ax.set_ylabel('Row offset',labelpad=1)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.text(.514,.108,'Column offset (pixels)',ha='center',fontsize=7.6)
    cax=fig.add_axes([.115,-.004,.805,.058])
    bar=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,.15,.30,.45,.60,.75])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=1.8,pad=1.5)
    bar.ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    out(fig,dest,'loss')

def diagram(dest):
    fig,ax=plt.subplots(figsize=(6.85,1.53))
    ax.set_xlim(-8.1,33.1)
    ax.set_ylim(-.42,6)
    ax.axis('off')
    for j,(label,y,p,col) in enumerate([('Centered',3.7,8,WARM),('Aligned',1.25,11,TEAL)]):
        ax.text(-7.8,y+.28,label,va='center',weight='bold',size=9,color=col)
        ax.text(-7.8,y-.38,f'{p} left, {16-p} right',va='center',size=7.2,color=GRAY)
        for i in range(32):
            u=i-p
            if not 0<=u<16:
                color='#e4eaee'
            else:
                color=['#b2deda','#357a88','#b2deda'][(u+3)//8]
            ax.add_patch(Rectangle((i,y-.42),1,.84,fc=color,ec='white',lw=.42))
        for i in [0,8,16,24,32]:
            ax.plot([i,i],[y-.55,y+.75],color=NAVY,lw=.85,ls=(0,(2,1)))
        for t in [p+5,p+13]:
            ax.plot([t,t],[y-.57,y+.48],color=col,lw=1.65)
            ax.plot(t,y-.61,'^',color=col,ms=3.2)
            ax.text(t,y-1.18,str(t),ha='center',va='center',color=col,fontsize=7.6,weight='bold')
        ax.plot([p,p,p+16,p+16],[y+.47,y+.74,y+.74,y+.47],lw=.7,color=NAVY)
        if j==0:
            ax.text(p+8,y+.9,'16 observed pixels',ha='center',fontsize=7.5,color=NAVY)
    for i in [0,8,16,24,32]:
        ax.text(i,5.58,str(i),ha='center',fontsize=7.3,color=GRAY)
        ax.plot([i,i],[5.35,5.18],lw=.7,color=NAVY)
    ax.plot([0,32],[5.27,5.27],lw=.6,color=GRAY)
    ax.text(-7.8,5.47,'Network grid',ha='left',fontsize=7.8,color=NAVY,weight='bold')
    out(fig,dest,'coordinates')

def style(ax):
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',lw=.55,color=LIGHT,zorder=0)
    ax.set_axisbelow(True)

def paired(src,dest):
    data=[[float(x['gain']) for x in rows(src,f'pairs_{q}')] for q in [20,80]]
    fig,ax=plt.subplots(figsize=(3.13,1.86))
    style(ax)
    for i,(y,col) in enumerate(zip(data,[TEAL,WARM])):
        y=np.sort(y)
        x=np.r_[0,y,1.76]
        ax.step(x,np.r_[0,np.arange(1,65),64],where='post',color=col,lw=1.45,label=('Q20','Q80')[i])
        ax.scatter(np.median(y),32,marker='o' if not i else 's',s=20,c=col,ec='white',lw=.5,zorder=5)
    ax.plot([0,.78],[32,32],lw=.65,ls=':',c=GRAY,zorder=0)
    ax.set_xlim(-.015,1.79)
    ax.set_ylim(-1,67)
    ax.set_yticks([0,16,32,48,64])
    ax.set_xticks(np.arange(0,1.8,.4))
    ax.set_ylabel('Cumulative images')
    ax.set_xlabel('PSNR gain over centered padding (dB)')
    ax.legend(frameon=False,loc='lower right',handlelength=1.5,fontsize=8)
    out(fig,dest,'gains')

def failures(src,dest):
    a=rows(src,'pairs_80')
    data=np.array([[float(r[k])-float(r['centered']) for k in ('raw','clip','dct')] for r in a])
    idx=np.argsort(data[:,2])
    fig,ax=plt.subplots(figsize=(3.14,1.9))
    style(ax)
    ax.axhline(0,color=GRAY,lw=.9)
    for j,col,marker,s,label in [(0,WARM,'x',11,'Edge'),(1,NAVY,'o',11,'Clipped')]:
        ax.scatter(np.arange(1,65),data[idx,j],c=col,marker=marker,s=s,lw=.75 if j==0 else 0,label=label,zorder=2+j)
    ax.plot(np.arange(1,65),data[idx,2],c=TEAL,lw=1.25,label='DCT',zorder=4)
    ax.set_ylim(-.47,.89)
    ax.set_xticks([1,16,32,48,64])
    ax.set_xlim(-1,66)
    ax.set_yticks([-.4,0,.4,.8])
    ax.set_xlabel('Image rank by DCT gain at Q80')
    ax.set_ylabel('PSNR gain (dB)')
    ax.legend(frameon=False,loc='upper left',fontsize=7.3,ncol=3,bbox_to_anchor=(-.04,1.17),columnspacing=1.05,handlelength=1.2)
    out(fig,dest,'detectors')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--analysis',type=Path,default=ROOT/'analysis')
    p.add_argument('--out',type=Path,default=ROOT/'figures')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    diagram(a.out)
    for fn in [landscapes,paired,failures]:
        fn(a.analysis,a.out)
