"""R4 report figure from saved outputs only: python -m src.recovered_patching_figures."""
import argparse
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('results/mechanism/recovered_patching')
COLORS=dict(full='#222222',probe='#eb6834',complement='#1baf7a',norm_random='#8a8984')

def render(results=OUT,output=None,overwrite=False):
    out=Path(results);figures=Path(output) if output is not None else out/'figures'
    targets=[figures/f'fig_recovered_patching.{ext}' for ext in ['png','pdf']]
    if not overwrite and any(p.exists() for p in targets):raise FileExistsError('Figure exists; use a new --output directory or explicit --overwrite')
    sources=[out/'summary.csv',out/'recovered_probe_metrics.csv',out/'baseline_scores.csv',Path('results/mechanism/patching/baseline_scores.csv')]
    s,p,b,clean=[pd.read_csv(f) for f in sources]
    p=p[p.cohort.eq('strict_pairs')].sort_values('layer')
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(6.5,5.4))
    axs[0,0].plot(p.layer,100*p.test_acc,'o-',color='#1baf7a',ms=3,label='Recovered probe')
    axs[0,0].axhline(100*b.correct.mean(),color='#2a78d6',ls='--',label='LEACE-only agreement')
    clean=clean[clean.recipient_id.isin(b.recipient_id)]
    axs[0,0].axhline(100*clean.correct.mean(),color='#8a8984',ls=':',label='Clean agreement')
    axs[0,0].set(title='A  Decoding and agreement',ylabel='Accuracy (%)',xlabel='Readout layer',xticks=[7,8,9,10,11,12],ylim=(45,104))
    axs[0,0].legend(loc='lower right',frameon=False)
    pooled=s[s.condition.eq('pp_rc')&s.recipient_number.eq(-1)&s.baseline_status.eq('all')]
    for method,label in [('full','Full'),('probe','Logistic'),('complement','Complement'),('norm_random','Norm-random')]:
        q=pooled[pooled.direction_type.eq('logistic')&pooled.method.eq(method)].sort_values('layer')
        axs[0,1].plot(q.layer,q.margin_loss,'o-',color=COLORS[method],ms=3,label=label)
        axs[0,1].fill_between(q.layer,q.margin_loss_lo,q.margin_loss_hi,color=COLORS[method],alpha=.12)
    axs[0,1].set_title('B  Conditional patching effects');axs[0,1].legend(frameon=False,ncol=2,columnspacing=.7,handlelength=1.4)
    for number,color,label in [(0,'#2a78d6','Plural donor → singular'),(1,'#eb6834','Singular donor → plural')]:
        q=s[s.condition.eq('pp_rc')&s.recipient_number.eq(number)&s.baseline_status.eq('all')&s.direction_type.eq('logistic')&s.method.eq('probe')].sort_values('layer')
        axs[1,0].plot(q.layer,q.margin_loss,'o-',color=color,ms=3,label=label)
        axs[1,0].fill_between(q.layer,q.margin_loss_lo,q.margin_loss_hi,color=color,alpha=.12)
        axs[1,0].plot(q.layer,q.same_number_margin_loss,ls='--',color=color)
    axs[1,0].set_title('C  Bidirectional logistic patch');axs[1,0].legend(frameon=False)
    for direction,color,label in [('logistic','#eb6834','Logistic'),('classmean','#2a78d6','Class mean')]:
        q=pooled[pooled.direction_type.eq(direction)&pooled.method.eq('probe')].sort_values('layer')
        axs[1,1].plot(q.layer,q.margin_loss,'o-',color=color,ms=3,label=label)
        axs[1,1].fill_between(q.layer,q.margin_loss_lo,q.margin_loss_hi,color=color,alpha=.12)
        q=pooled[pooled.direction_type.eq(direction)&pooled.method.eq('norm_random')].sort_values('layer')
        axs[1,1].plot(q.layer,q.margin_loss,ls='--',color=color)
    axs[1,1].set_title('D  Direction definitions');axs[1,1].legend(frameon=False)
    for ax in [axs[0,1],axs[1,0],axs[1,1]]:
        ax.axhline(0,color='#8a8984',ls=':',lw=.7);ax.set(xlabel='Patch layer',ylabel='Margin loss (logits)',xticks=[8,9,10,11])
        ax.margins(y=.2)
    axs[0,1].set_ylim(-.10,2.6)
    axs[1,0].set_ylim(-.04,.60)
    fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.94,wspace=.38,hspace=.48)
    figures.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(figures/f'fig_recovered_patching.{ext}',dpi=400)
    plt.close(fig)
    (figures/'manifest.json').write_text(json.dumps(dict(inputs={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),width_inches=6.5,min_font_pt=9,dpi=400),indent=2)+'\n')
    print('Rendered R4 figure')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=OUT);p.add_argument('--output',type=Path);p.add_argument('--overwrite',action='store_true')
    a=p.parse_args();render(a.results,a.output,a.overwrite)
if __name__=='__main__':main()
