"""Render recovery-geometry and conditioned-recovery report panels from saved CSVs.

Run from the repository root: python -m src.report_recovery_figures
No model inference is performed; historical scientific tables remain unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import report_figures as rf

ROOT = Path(__file__).resolve().parents[1]


def main(output=None):
    OUT = Path(output) if output else ROOT / 'results/report_figures'
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,
        'axes.titlesize':9,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left',
        'pdf.fonttype':42,'savefig.bbox':None})
    r=pd.read_csv(ROOT/'results/mechanism/geometry/recovery_layer07.csv')
    fig,axs=plt.subplots(1,3,figsize=(6.5,2.15))
    axs[0].plot(r.layer,100*r.fresh_probe_test_acc,'o-',color=rf.BLUE,ms=3)
    axs[0].axhline(50,color=rf.GRAY,ls=':',lw=.8)
    axs[0].set(xlabel='Layer',ylabel='Fresh-probe accuracy (%)',ylim=(45,103),xticks=[7,8,10,12],title='a  Original 238-item cohort')
    q=r[r.layer.between(8,11)]
    axs[1].plot(q.layer,q.cos_meandiff_rec_vs_orig_last,'o-',color=rf.GREEN,label='Class mean',ms=3)
    axs[1].plot(q.layer,q.cos_logistic_rec_vs_orig_last,'s--',color=rf.ORANGE,label='Raw logistic',ms=3)
    axs[1].set(xlabel='Layer',ylabel='Recovered–clean cosine',ylim=(0,1),xticks=[8,9,10,11],title='b  Direction alignment');axs[1].legend(fontsize=8.5)
    axs[2].plot(q.layer,q.meandiff_norm_ratio_rec_vs_orig,'o-',color=rf.GREEN,ms=3)
    axs[2].set(xlabel='Layer',ylabel='Class-mean norm ratio',ylim=(0,1),xticks=[8,9,10,11],title='c  Recovered / clean');axs[2].axhline(1,color=rf.GRAY,ls=':',lw=.8)
    fig.tight_layout(pad=.7)
    for ext in ['png','pdf']:fig.savefig(OUT/f'fig_recovery_geometry.{ext}',dpi=400)
    plt.close(fig)
    # Render four matched recovery conditions directly from the current source tables.
    s=pd.read_csv(ROOT/'results/mechanism/source_recovery/recovery_summary.csv');p=pd.read_csv(ROOT/'results/mechanism/source_recovery/recovery_probes.csv')
    configs=[('none',False),('late_group',False),('none',True),('late_group',True)]
    b=[];d=[]
    for head,blocked in configs:
     a=s[(s.erase_layer==7)&s.erased&(s.head_set==head)&(s.all_prior==blocked)&(s.structure=='pp+rc')];assert len(a)==1;b.append(100*a.accuracy.iloc[0])
     a=p[(p.erase_layer==7)&p.erased&(p.head_set==head)&(p.all_prior==blocked)&(p.probe_layer==12)];assert len(a)==1;d.append(100*a.test_acc.iloc[0])
    fig,axs=plt.subplots(1,2,figsize=(6.5,1.95))
    for ax,v,title in zip(axs,[b,d],['a  Agreement','b  Fresh L12 decoding']):
     ax.bar(range(4),v,color=rf.BLUE if ax is axs[0] else rf.GREEN)
     ax.set(xticks=range(4),xticklabels=['LEACE','+heads','+block','+both'],ylim=(0,105),ylabel='Accuracy (%)',title=title)
     for i,x in enumerate(v):ax.text(i,x+1,f'{x:.1f}',ha='center',va='bottom',fontsize=8.5)
    fig.tight_layout(pad=.7)
    for ext in ['png','pdf']:fig.savefig(OUT/f'fig_conditioned_recovery.{ext}',dpi=400)
    sources = ['results/mechanism/geometry/recovery_layer07.csv',
        'results/mechanism/geometry/recovery_layer07_metadata.json',
        'results/mechanism/source_recovery/recovery_summary.csv',
        'results/mechanism/source_recovery/recovery_probes.csv']
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    record = {'inputs': {name: digest(ROOT/name) for name in sources},
        'outputs': {name: digest(OUT/name) for name in
            ['fig_recovery_geometry.png', 'fig_recovery_geometry.pdf',
             'fig_conditioned_recovery.png', 'fig_conditioned_recovery.pdf']},
        'geometry': {'test_n':238,'erasure':'original cache-fitted L7 last-token LEACE',
                     'decoding_layers':[7,8,9,10,11,12],'geometry_layers':[8,9,10,11],
                     'uncertainty':'descriptive, no intervals'},
        'conditioned': {'test_n':224,'erasure':'full-precision PP/RC L7 LEACE',
            'conditions':['LEACE','+late heads','+all-prior block','+both'],
            'agreement_percent':b,'fresh_probe_accuracy_percent':d,
            'uncertainty':'descriptive, no intervals'}}
    (OUT/'recovery_panels_manifest.json').write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    main(parser.parse_args().output)
