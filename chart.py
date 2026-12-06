from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import read
def figure(data,out):
    groups=read(data/'group_results.csv'); people=read(data/'candidate_results.csv')
    fg='#172D36';muted='#536971'
    colors=['#455B74','#007A71','#B34C2A']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':fg,'axes.labelcolor':fg,'xtick.color':muted,'ytick.color':muted})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9,3.6),gridspec_kw={'width_ratios':[1.07,1]})
    fig.subplots_adjust(left=.075,right=.98,bottom=.23,top=.78,wspace=.40)
    fig.text(.06,.95,'How screening scores changed',fontweight='bold',fontsize=15,va='top')
    ax.set_title('Mean match score',loc='left',fontsize=10,fontweight='bold',pad=10)
    bx.set_title('Change for each résumé',loc='left',fontsize=10,fontweight='bold',pad=10)
    for i,(g,c) in enumerate(zip(groups,colors)):
        b,a=[float(g[k]) for k in ['before','after']]
        ax.plot([0,1],[b,a],color=c,linewidth=1.8,marker='o',ms=4)
        for x,m,k in [(0,b,'before'),(1,a,'after')]:
            lo,hi=[float(g[k+'_'+v]) for v in ['lo','hi']]
            ax.errorbar(x,m,yerr=[[m-lo],[hi-m]],color=c,capsize=3,lw=.9)
            ax.text(x+(-.045 if x==0 else .045),m,f'{m:.2f}',ha='right' if not x else 'left',va='center',color=c,fontsize=8,fontweight='bold')
        vals=sorted(float(r['change']) for r in people if r['baseline_group']==g['group'])
        bx.scatter(vals,2-i+np.linspace(-.12,.12,10),color=c,alpha=.67,s=15,edgecolors='white',linewidth=.4,zorder=3)
        bx.scatter(float(g['change']),2-i,color=c,s=46,marker='D',edgecolors='white',linewidth=.8,zorder=4)
    ax.set(xlim=(-.39,1.39),ylim=(66,80),xticks=[0,1],xticklabels=['Original','Second run'],yticks=[68,72,76,80])
    bx.axvline(0,color='#9BAAAF',lw=1)
    bx.set_yticks([2,1,0],['Top','Middle','Bottom']);bx.set_ylim(-.5,2.5)
    bx.set_xlabel('Score-point change',fontsize=8)
    for axis in (ax,bx):
        axis.spines[['top','right','left']].set_visible(False);axis.spines['bottom'].set_color('#B6C5C8');axis.tick_params(length=0,pad=5)
    ax.grid(axis='y',color='#E1E7E6',linewidth=.6);ax.set_axisbelow(True)
    bx.grid(axis='x',color='#E1E7E6',linewidth=.6);bx.set_axisbelow(True)
    fig.text(.06,.040,'Ten résumés per group. Whiskers show 95% within-group bootstrap intervals for the mean. Diamonds mark mean changes.',fontsize=8,color=muted)
    fig.savefig(out,dpi=300,facecolor='white');plt.close(fig)

