"""Readable final-report figures from saved results only.

Run: python -m src.report_figures
Original figures and scientific tables are retained at their existing paths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT=Path('results/report_figures')
BLUE,ORANGE,GREEN,GRAY,INK='#2a78d6','#eb6834','#1baf7a','#8a8984','#111111'
INPUTS={}


def read(path):
    INPUTS[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return pd.read_csv(path)


def finish(fig,name):
    fig.set_figwidth(6.5)
    if name == 'fig04_erasure_failure':
        # Multiline labels fit short panels without clipping their upper edge.
        for ax, label in zip(fig.axes, ['Agreement\naccuracy (%)', 'Signed margin\n(logits)',
                                      'Item fraction\n≤ margin', 'Item fraction\n≤ margin']):
            ax.set_ylabel(label)
    if name == 'fig05_attention_extension':
        fig.axes[0].set_ylabel('Agreement\naccuracy (%)')
    fig.tight_layout(pad=.6,rect=(0,0,1,.84) if getattr(fig,'report_top_legend',False) else (0,0,1,1))
    # Fixed 6.5-inch canvas: 9-point labels stay 9-point at the Docs display width.
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=400,bbox_inches=None)
    plt.close(fig)


def layer_axis(ax,ylabel):
    ax.set(xlabel='Layer',ylabel=ylabel,xticks=[1,4,7,9,12])


def main(output=None):
    global OUT
    if output is not None:
        OUT = Path(output)
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.labelsize':9,'axes.titlesize':9,
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titlelocation':'left','pdf.fonttype':42,'savefig.bbox':None})
    # Schematic: formulas are the implemented affine operations; no synthetic results added.
    fig,ax=plt.subplots(figsize=(6.5,1.65));ax.axis('off')
    ax.text(.01,.90,'a  Subject determines agreement',weight='bold')
    ax.text(.01,.69,'The dog next to the rivers  →  is / *are')
    ax.text(.01,.47,'The dogs next to the river  →  are / *is')
    ax.text(.01,.20,'Read / edit: subject = dog(s); last = river(s)',color=INK)
    ax.text(.56,.90,'b  Training-fitted edits',weight='bold')
    ax.text(.56,.67,"Probe: h′ = h − u[uᵀ(h − μ)]",color=ORANGE)
    ax.text(.56,.43,"LEACE: h′ = μ + P(h − μ)",color=BLUE)
    ax.text(.56,.17,'Edited state → remaining blocks → verb logits')
    finish(fig,'fig01_setup')
    probe=read('results/probe_results.csv');causal=read('results/interventions/causal_method_summary.csv')
    fig,axs=plt.subplots(1,3,figsize=(6.5,2.0))
    for pos,col,label in [('subj',GREEN,'Subject'),('last',INK,'Last')]:
        q=probe[probe.pos.eq(pos)].sort_values('layer');axs[0].plot(q.layer,q.test_acc,color=col,label=label)
    q=causal[causal.erasure.eq('leace')].sort_values('layer');axs[0].plot(q.layer,q.post_erasure_probe_acc,color=BLUE,ls='--',label='LEACE, last')
    for method,col,label in [('leace',BLUE,'LEACE'),('probe_dir',ORANGE,'Probe ablation'),('random_dir',GRAY,'Random')]:
        q=causal[causal.erasure.eq(method)].sort_values('layer')
        axs[1].plot(q.layer,100*q.acc,color=col,label=label)
        axs[2].plot(q.layer,100*q.effect,color=col)
        axs[2].fill_between(q.layer,100*q.effect_ci_low,100*q.effect_ci_high,color=col,alpha=.12)
    axs[0].axhline(.5,color=GRAY,ls=':',lw=.7);axs[0].set_ylim(.45,1.04)
    for ax,title,y in zip(axs,['a  Linear decoding','b  Agreement','c  Margin removed'],['Test accuracy','Accuracy (%)','Margin removed (%)']):
        layer_axis(ax,y);ax.set_title(title)
    axs[0].legend(fontsize=9,loc='lower right');axs[1].legend(fontsize=9,loc='lower left')
    finish(fig,'fig02_decodability_behavior')
    direct=read('results/mechanism/directional_patching/directional_summary.csv')
    direct=direct[direct.condition.eq('pp_rc')&direct.recipient_number.eq(-1)]
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.1))
    for ax,pos,title in zip(axs,['subj','last'],['a  Subject token','b  Last token']):
        for method,col,label in [('full',INK,'Full'),('probe',ORANGE,'Probe'),('complement',GREEN,'Complement'),('norm_random',GRAY,'Norm-random')]:
            q=direct[direct.position.eq(pos)&direct.method.eq(method)].sort_values('layer')
            if q.empty:raise ValueError(f'Missing directional condition: {pos}, {method}')
            ax.plot(q.layer,q.margin_loss,'o-',color=col,label=label,ms=3)
            ax.fill_between(q.layer,q.ci_low,q.ci_high,color=col,alpha=.12)
        layer_axis(ax,'Margin loss (logits)');ax.set_title(title);ax.axhline(0,color=GRAY,lw=.6)
    axs[0].legend(ncol=2,fontsize=9);finish(fig,'fig03_directional_patching')
    fail=read('results/mechanism/erasure_failure/summary.csv');fail=fail[fail.structure.eq('pp+rc')]
    items=read('results/mechanism/erasure_failure/item_scores.csv')
    fig,axs=plt.subplots(2,2,figsize=(6.5,2.7))
    for pos,col,label in [('subj',GREEN,'Subject'),('last',INK,'Last')]:
        for c,ls in [(True,'-'),(False,'--')]:
            q=fail[fail.position.eq(pos)&fail.congruent.eq(c)].sort_values('layer')
            for ax,metric,scale in [(axs[0,0],'accuracy',100),(axs[0,1],'mean_margin',1)]:
                ax.plot(q.layer,q[metric]*scale,color=col,ls=ls,label=label+(' C' if c else ' I'))
                ax.fill_between(q.layer,q[metric+'_lo']*scale,q[metric+'_hi']*scale,color=col,alpha=.08)
    for ax,pos,L in [(axs[1,0],'subj',1),(axs[1,1],'last',12)]:
        for c,col,label in [(True,BLUE,'Congruent'),(False,ORANGE,'Incongruent')]:
            q=items[items.position.eq(pos)&items.layer.eq(L)&items.congruent.eq(c)]
            v=np.sort(q.logit_diff);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=col,label=label)
        ax.axvline(0,color=GRAY,ls=':',lw=.7);ax.set(xlabel='Signed margin (logits)',ylabel='Item fraction ≤ margin')
        ax.set_title(f'{"c" if pos=="subj" else "d"}  {"Subject" if pos=="subj" else "Last"}, layer {L}')
    layer_axis(axs[0,0],'Agreement accuracy (%)');layer_axis(axs[0,1],'Signed margin (logits)')
    axs[0,0].set_title('a  Position × congruence');axs[0,1].set_title('b  Correct − incorrect verb')
    axs[0,0].legend(ncol=2);axs[1,0].legend();axs[0,1].axhline(0,color=GRAY,ls=':',lw=.7)
    finish(fig,'fig04_erasure_failure')
    att=read('results/mechanism/attention_extension/summary.csv');att=att[att.cohort.eq('pp+rc')]
    split=read('results/mechanism/attention_extension/congruence_summary.csv');split=split[split.structure.eq('pp+rc')]
    fig,axs=plt.subplots(2,2,figsize=(6.5,3.1))
    conds=[('last_single',BLUE,'Last: one block'),('last_from',ORANGE,'Last: L–12'),('after_single',GREEN,'All later: one block'),('after_from',INK,'All later: L–12')]
    for name,col,label in conds:
        q=att[att.knockout.eq(name)].sort_values('layer')
        for ax,metric,scale in [(axs[0,0],'accuracy',100),(axs[0,1],'margin_loss',1)]:
            ax.plot(q.layer,q[metric]*scale,color=col,label=label)
            ax.fill_between(q.layer,q[metric+'_lo']*scale,q[metric+'_hi']*scale,color=col,alpha=.08)
    for ax,name,title in [(axs[1,0],'last_from','c  Last query, L–12'),(axs[1,1],'after_from','d  All later queries, L–12')]:
        for c,col,label in [(True,BLUE,'Congruent'),(False,ORANGE,'Incongruent')]:
            q=split[split.knockout.eq(name)&split.congruent.eq(c)].sort_values('layer')
            ax.plot(q.layer,q.mean_margin,color=col,label=label)
            ax.fill_between(q.layer,q.mean_margin_lo,q.mean_margin_hi,color=col,alpha=.12)
        ax.axhline(0,color=GRAY,ls=':',lw=.7);layer_axis(ax,'Signed margin (logits)');ax.set_title(title)
    layer_axis(axs[0,0],'Agreement accuracy (%)');layer_axis(axs[0,1],'Margin loss (logits)')
    axs[0,0].set_title('a  Subject-key knockout');axs[0,1].set_title('b  Matched margin loss')
    axs[0,0].legend(fontsize=9);axs[1,0].legend(fontsize=9)
    finish(fig,'fig05_attention_extension')
    geo=read('results/mechanism/geometry/direction_pairs.csv');geo=geo[geo.direction.eq('meandiff')&geo.pos_a.eq('subj')&geo.pos_b.eq('last')]
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.5))
    for ax,column,title,vmin,vmax in [(axs[0],'cosine','a  Class-mean cosine',-1,1),(axs[1],'transfer_auc','b  Transfer test AUC',0,1)]:
        im=ax.imshow(geo.pivot(index='layer_a',columns='layer_b',values=column),origin='lower',vmin=vmin,vmax=vmax,cmap='RdBu_r')
        ax.set(xlabel='Last-token layer',ylabel='Subject-direction layer',xticks=[0,4,8,12],yticks=[0,4,8,12]);ax.set_title(title)
        fig.colorbar(im,ax=ax,fraction=.045,pad=.03)
    finish(fig,'fig06a_direction_geometry')
    heads=read('results/mechanism/heads/head_scores.csv');heads=heads.assign(rank_train=heads.gap_ref_train.abs()).nlargest(6,'rank_train')
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.1));xx=np.arange(6)
    axs[0].bar(xx,heads.gap_ref_train,color=BLUE);axs[1].bar(xx,heads.attn_subject,color=GREEN)
    for ax,title,y in [(axs[0],'a  Train-only projected gap','Plural − singular projection'),(axs[1],'b  Subject attention (val + test)','Mean attention weight')]:
        ax.set(xticks=xx,xticklabels=heads['head'],ylabel=y);ax.tick_params(axis='x',rotation=35);ax.set_title(title)
    finish(fig,'fig06b_head_identification')
    h=read('results/mechanism/head_validation/summary.csv');h=h[h.structure.eq('pp+rc')&h.recipient_number.eq(-1)]
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.35))
    for method,col,label in [('patch',ORANGE,'Opposite patch'),('mean',BLUE,'Mean ablation')]:
        q=h[h.selection.eq('train_top')&h.method.eq(method)&h.donor_type.eq('opposite_number' if method=='patch' else 'train_mean')]
        ind=q[q.head_set.str.startswith('individual_')].set_index('head_set').reindex(['individual_'+v for v in heads['head']])
        axs[0].errorbar(xx+(-.07 if method=='patch' else .07),ind.margin_loss,yerr=np.vstack([ind.margin_loss-ind.margin_loss_lo,ind.margin_loss_hi-ind.margin_loss]),fmt='o',ms=3,color=col,label=label,capsize=2)
        top=q[q.head_set.str.startswith('top_')|q.head_set.eq('individual_L7H4')].sort_values('k')
        axs[1].plot(top.k,top.margin_loss,'o-',color=col,label=label,ms=3)
        axs[1].fill_between(top.k,top.margin_loss_lo,top.margin_loss_hi,color=col,alpha=.12)
        random=h[h.selection.eq('random')&h.method.eq(method)&h.donor_type.eq('opposite_number' if method=='patch' else 'train_mean')]
        random=random[random.head_set.str.startswith('top_')|random.head_set.eq('individual_L7H4')].groupby('k').margin_loss.agg(['mean','std']).reset_index()
        axs[1].plot(random.k,random['mean'],ls='--',color=col)
        axs[1].fill_between(random.k,random['mean']-random['std'],random['mean']+random['std'],color=col,alpha=.07,hatch='///',edgecolor=col)
    axs[0].set(xticks=xx,xticklabels=heads['head'],ylabel='Margin loss (logits)');axs[0].tick_params(axis='x',rotation=35);axs[0].set_title('a  Individual candidates');axs[0].legend()
    axs[1].set(xlabel='Number of selected heads, k',ylabel='Margin loss (logits)',xticks=range(1,7));axs[1].set_title('b  Cumulative; dashed = random')
    finish(fig,'fig07_head_validation')
    proj=read('results/mechanism/source_recovery/source_group_summary.csv');proj=proj[proj.split.eq('test')&proj.structure.eq('pp+rc')]
    ko=read('results/mechanism/source_recovery/source_summary.csv');ko=ko[ko.structure.eq('pp+rc')]
    names=['subject','intermediate','attractor_span','opening_determiner','self'];labels=['Subject','Intermediate','Attractor','The','Self'];q=proj.set_index('source').loc[names];k=ko.set_index('source').loc[['subject','intermediate','attractor','opening_determiner','self']]
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.2));xx=np.arange(5)
    axs[0].bar(xx,q.number_gap,color=BLUE);axs[0].errorbar(xx,q.number_gap,yerr=np.vstack([q.number_gap-q.gap_lo,q.gap_hi-q.number_gap]),fmt='none',ecolor=INK,capsize=2)
    axs[1].bar(xx,k.margin_loss,color=ORANGE);axs[1].errorbar(xx,k.margin_loss,yerr=np.vstack([k.margin_loss-k.ci_low,k.ci_high-k.margin_loss]),fmt='none',ecolor=INK,capsize=2)
    for ax,title,y in [(axs[0],'a  Clean projected source gap','Plural − singular projection'),(axs[1],'b  Source-specific knockout','Margin loss (logits)')]:
        ax.set(xticks=xx,xticklabels=labels,ylabel=y);ax.tick_params(axis='x',rotation=25);ax.set_title(title);ax.axhline(0,color=GRAY,lw=.7)
    finish(fig,'fig08_head_sources')
    rs=read('results/mechanism/source_recovery/recovery_summary.csv');rp=read('results/mechanism/source_recovery/recovery_probes.csv')
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.0));xx=np.arange(4)
    configurations=[('none',False),('late_group',False),('none',True),('late_group',True)]
    behavior=[];decoding=[];auc=[]
    for head,prior in configurations:
        behavior.append(rs[rs.erase_layer.eq(7)&rs.head_set.eq(head)&rs.erased&rs.all_prior.eq(prior)&rs.structure.eq('pp+rc')].accuracy.iloc[0])
        cell=rp[rp.erase_layer.eq(7)&rp.head_set.eq(head)&rp.erased&rp.all_prior.eq(prior)&rp.probe_layer.eq(12)].iloc[0]
        decoding.append(cell.test_acc);auc.append(cell.auc)
    labels=['LEACE','+heads','+block','+both']
    axs[0].bar(xx,100*np.array(behavior),color=BLUE);axs[0].set(ylabel='Agreement accuracy (%)',ylim=(0,105))
    axs[1].plot(xx,decoding,'o-',color=GREEN,label='Default accuracy');axs[1].plot(xx,auc,'s--',color=ORANGE,label='ROC AUC');axs[1].set(ylabel='Fresh L12 probe metric',ylim=(.5,1.02));axs[1].legend()
    for ax,title in zip(axs,['a  Same 224 PP/RC examples','b  Decoding persists']):ax.set(xticks=xx,xticklabels=labels);ax.set_title(title)
    finish(fig,'fig09_conditioned_heads')
    r=read('results/mechanism/residual_diagnostics/summary.csv');r=r[r.split.eq('test')&r.structure.eq('pp+rc')]
    fig,axs=plt.subplots(1,3,figsize=(6.5,2.25))
    for name,col,label in [('clean',GRAY,'Clean'),('attention_only',GREEN,'Block only'),('leace',BLUE,'LEACE'),('leace_attention_block',ORANGE,'LEACE + block')]:
        q=r[r.condition.eq(name)]
        for ax,metric,scale in [(axs[0],'standardized_mean_gap',1),(axs[1],'relative_variance_difference',100),(axs[2],'relative_norm_difference',100)]:
            ax.plot(q.layer,q[metric]*scale,'o-',color=col,label=label,ms=3)
    for ax,title,y in zip(axs,['a  Mean gap','b  Variance','c  Activation norm'],['Gap / within-class RMS','Relative trace difference (%)','Relative mean difference (%)']):
        ax.set(xlabel='Layer',ylabel=y,xticks=[7,8,12]);ax.set_title(title)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=4,fontsize=9,frameon=False);fig.report_top_legend=True
    finish(fig,'fig10_residual_moments')
    manifest=dict(display_width_inches=6.5,dpi=400,min_label_pt=9,inputs=INPUTS,
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  figures=[dict(png=str(p),pdf=str(p.with_suffix('.pdf')),png_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(OUT.glob('*.png'))],
                  R2='results/mechanism/unified_summary/figures/fig_unified_summary.png',
                  R4='results/mechanism/recovered_patching/figures/fig_recovered_patching.png',scope='Rendering only; saved measurements retained')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Rendered',len(manifest['figures']),'figures')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    main(parser.parse_args().output)
