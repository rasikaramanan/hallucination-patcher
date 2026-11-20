"""Plot exploratory top-prompt first-token flips from the finished Mode A run.

Rank by number of successful MATCHA target layers, then largest margin gain
among successful layers, then item ID. No reruns, map fitting or GPU required.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import textwrap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_states import atomic_json, exclusive_output, read_json, require, sha
from stitch import descriptors, read_record, record_path

ROOT = Path(__file__).resolve().parents[1]
POPULATION = 'primary'


def rank_prompts(records):
    """A flip means argmax == frozen c, not merely margin(c,w) > 0."""
    ranked = []
    for record in records:
        baseline = record['baseline']['targets'][POPULATION]
        require(not baseline['hit'] and baseline['winner'] == 'w', 'Expected a wrong baseline')
        trials = record['conditions']['gemma_right']
        hits = [r for r in trials if r['targets'][POPULATION]['hit']]
        gain = lambda r: r['targets'][POPULATION]['margin'] - baseline['margin']
        require(all(math.isfinite(gain(r)) for r in trials), 'Non-finite margin gain')
        best = min(hits, key=lambda r: (-gain(r), r['layer'])) if hits else None
        indexed = {name:{r['layer']:r for r in rows} for name,rows in record['conditions'].items()}
        exclusive = [r['layer'] for r in hits if all(not indexed[name][r['layer']]['targets'][POPULATION]['hit']
                                                   for name in ('gemma_wrong','shuffled'))]
        ranked.append(dict(item_id=record['task']['item_id'],question_id=record['task']['question_id'],
                           flip_count=len(hits),successful_layers=[r['layer'] for r in hits],
                           max_success_margin_gain=gain(best) if best else None,
                           best_success_layer=best['layer'] if best else None,
                           baseline_margin=baseline['margin'],
                           wrong_donor_flip_count=sum(r['targets'][POPULATION]['hit'] for r in record['conditions']['gemma_wrong']),
                           shuffled_flip_count=sum(r['targets'][POPULATION]['hit'] for r in record['conditions']['shuffled']),
                           control_exclusive_flip_layers=exclusive))
    return sorted(ranked,key=lambda r:(-r['flip_count'],
                                       -(r['max_success_margin_gain'] if r['max_success_margin_gain'] is not None else -math.inf),
                                       r['item_id']))


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def draw_figures(out, selected, records, design):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, TwoSlopeNorm
    from matplotlib.patches import Patch
    colors={'gemma_right':'#176ca4','gemma_wrong':'#bf6b25','shuffled':'#8c4794'}
    labels={'gemma_right':'Gemma correct donor','gemma_wrong':'Gemma wrong donor','shuffled':'Shuffled donor'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.bbox':'tight','svg.fonttype':'none'})
    n=len(selected)
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=210)
        fig.savefig(out/(name+'.svg'))
        plt.close(fig)
    def record(model,item):
        return records[(model,item['item_id'])]
    # Binary result: a margin increase alone does not imply a successful flip.
    fig,ax=plt.subplots(figsize=(15,max(5.6,n*.72+2)))
    grid=[[int(t['targets'][POPULATION]['hit']) for t in record('matcha',item)['conditions']['gemma_right']]
          for item in selected]
    ax.imshow(grid,cmap=ListedColormap(['#e9edf0','#22876f']),vmin=0,vmax=1,aspect='auto',interpolation='none')
    for i,item in enumerate(selected):
        for layer in item['control_exclusive_flip_layers']:
            ax.text(layer-1,i,'*',color='white',ha='center',va='center',fontsize=17,fontweight='bold')
    ax.set(xticks=range(25),xticklabels=range(1,26),
           yticks=range(n),yticklabels=[f"{i+1}. {r['item_id']}  ({r['flip_count']}/25)" for i,r in enumerate(selected)],
           xlabel='Ministral target layer; MATCHA mixes all 26 Gemma source layers')
    ax.set_xticks([i-.5 for i in range(26)],minor=True)
    ax.set_yticks([i-.5 for i in range(n+1)],minor=True)
    ax.grid(which='minor',color='white',linewidth=1.4); ax.tick_params(which='minor',length=0)
    ax.legend(handles=[Patch(facecolor='#22876f',label='Flipped to frozen correct token c'),
                       Patch(facecolor='#e9edf0',label='Did not flip to c')],
              loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2,frameon=False)
    fig.suptitle(f'Top {n} prompts by successful MATCHA patch layers',fontsize=17,y=1.02)
    fig.text(.5,-.045,'* Correct donor flips; both wrong and shuffled donors fail at the same layer.\n'
             'Exploratory examples selected after results; first-token hits, not full-answer accuracy.',
             ha='center',fontsize=10)
    fig.tight_layout(); save(fig,'matcha_successful_layers')
    # Show complete margin curves, controls and the untouched baseline for every example.
    rows=math.ceil(n/2)
    fig,axes=plt.subplots(rows,2,figsize=(15,rows*3.25+1),squeeze=False)
    for i,(ax,item) in enumerate(zip(axes.flat,selected)):
        data=record('matcha',item)
        for name,color in colors.items():
            trials=data['conditions'][name]
            x=[t['layer'] for t in trials]
            y=[t['targets'][POPULATION]['margin'] for t in trials]
            ax.plot(x,y,color=color,label=labels[name],lw=1.6,alpha=1 if name=='gemma_right' else .65)
            if name=='gemma_right':
                hits=[t for t in trials if t['targets'][POPULATION]['hit']]
                ax.scatter([t['layer'] for t in hits],[t['targets'][POPULATION]['margin'] for t in hits],
                           color=color,s=20,zorder=4,label='Correct-token flip')
        ax.axhline(item['baseline_margin'],ls='--',color='#555555',lw=1,label='Unpatched Ministral')
        ax.axhline(0,color='#aaaaaa',lw=.7)
        title=f"{i+1}. {item['item_id']} — {item['flip_count']}/25 flips"
        question=textwrap.fill(item['question'],width=84,max_lines=2,placeholder='…')
        ax.set(title=title+'\n'+question,xlabel='Ministral target layer',ylabel='logit(c) − logit(w)',xticks=[1,5,10,15,20,25])
        ax.title.set_fontsize(9); ax.grid(alpha=.15,axis='y')
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    handles,names=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='upper center',ncol=5,bbox_to_anchor=(.5,.99),fontsize=9)
    fig.suptitle('MATCHA patch outcomes and donor controls for the selected prompts',fontsize=16,y=1.012)
    fig.text(.5,-.005,'Dots mark argmax == c. Positive c−w margin alone may still lose to another token.\n'
             'Selected examples are descriptive; they do not replace the full-population analysis.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.02,1,.97]); save(fig,'matcha_prompt_margin_curves')
    # Ridge is the recorded single-source-layer instrument. Do not attribute a
    # MATCHA intervention to any single source layer or fabricate unrun cells.
    sources=design['intervention']['ridge_source_layers']
    targets=design['intervention']['ridge_target_layers']
    all_gains=[]
    for item in selected:
        for source in sources:
            data=record(f'ridge_s{source:02d}',item)
            b=data['baseline']['targets'][POPULATION]['margin']
            all_gains.extend(t['targets'][POPULATION]['margin']-b for t in data['conditions']['gemma_right'])
    limit=max(abs(v) for v in all_gains) or 1
    fig,axes=plt.subplots(rows,2,figsize=(13,rows*3.45+1),squeeze=False,layout='constrained')
    for i,(ax,item) in enumerate(zip(axes.flat,selected)):
        grid=[]; hit_cells=[]
        for a,source in enumerate(sources):
            data=record(f'ridge_s{source:02d}',item)
            b=data['baseline']['targets'][POPULATION]['margin']
            trials={t['layer']:t for t in data['conditions']['gemma_right']}
            grid.append([trials[target]['targets'][POPULATION]['margin']-b for target in targets])
            hit_cells.extend((a,j) for j,target in enumerate(targets) if trials[target]['targets'][POPULATION]['hit'])
        image=ax.imshow(grid,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto')
        for a,b in hit_cells:
            ax.text(b,a,'*',ha='center',va='center',fontsize=16,
                    color='white' if abs(grid[a][b])>.55*limit else 'black',fontweight='bold')
        ax.set(xticks=range(len(targets)),xticklabels=targets,yticks=range(len(sources)),yticklabels=sources,
               xlabel='Ministral target layer',ylabel='Gemma source layer',
               title=f"{i+1}. {item['item_id']} — {len(hit_cells)}/{len(sources)*len(targets)} ridge cells flip")
        ax.title.set_fontsize(10)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.colorbar(image,ax=list(axes.flat),shrink=.65,label='Increase in logit(c) − logit(w) over unpatched Ministral')
    fig.suptitle('Explicit Gemma → Ministral layer pairs: ridge maps on the same selected prompts\n'
                 '* Successful correct-token flip; colors show margin gain. Only recorded grid cells are shown.',fontsize=13)
    save(fig,'ridge_source_target_flips')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--top',type=int,default=10)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    require(args.top>0,'--top must be positive')
    out=(args.out or ROOT/f'Numerical/top{args.top}_prompt_flips').resolve()
    run=ROOT/'Runs/stitching/mode_a'
    manifest=read_json(run/'run_manifest.json'); summary=read_json(run/'summary.json')
    require(summary['complete'] and not manifest['pilot'] and not manifest['include_secondary'],'Expected full main run')
    binding=sha(run/'run_manifest.json')
    require(summary['manifest_sha256']==binding,'Run summary binding differs')
    design=read_json(ROOT/'Numerical/design.json')
    specs=descriptors(design)
    require(manifest['descriptors']==specs,'Layer descriptors differ from registration')
    for name,digest in manifest['source_sha256'].items():
        require(sha(ROOT/name)==digest,'Bound run source changed: '+name)
    tasks=[t for t in manifest['tasks'] if t['kind']=='repair']
    require(len(tasks)==133 and len({t['item_id'] for t in tasks})==133,'Wrong primary prompt population')
    metadata={r['item_id']:r for r in read_json(ROOT/'Numerical/eval_items.json')['primary']}
    records={}; record_hashes={}
    for spec in specs:
        for task in tasks:
            path=record_path(run,spec,task)
            records[(spec['id'],task['item_id'])]=read_record(path,task,spec,binding)
            record_hashes[str(path.relative_to(ROOT)).replace('\\','/')]=sha(path)
    ranking=rank_prompts([records[('matcha',t['item_id'])] for t in tasks])
    eligible=[r for r in ranking if r['flip_count']>0]
    require(len(eligible)>=args.top,f'Only {len(eligible)} prompts have any successful MATCHA layer; reduce --top')
    selected=[]
    for rank,item in enumerate(eligible[:args.top],1):
        info=metadata[item['item_id']]
        selected.append(dict(rank=rank,**item,question=info['question'],variant_id=info['variant_id'],
                             canonical_answer=info['canonical_answer'],gemma_correct_answer=info['gemma_correct_answer'],
                             ministral_wrong_answer=info['ministral_wrong_answer'],
                             target_correct_answer=info['ministral_correct_answer'],
                             correct_token_id=info['correct_token_id'],wrong_token_id=info['wrong_token_id']))
    import matplotlib
    plot_manifest=dict(schema_version=1,exploratory=True,top=args.top,run_manifest_sha256=binding,
                       ranking='Number of successful MATCHA gemma_right target layers DESC; maximum margin gain among hits DESC; item_id ASC',
                       population='133 registered primary prompts; repeated questions retained as separate prompt wordings',
                       success='Saved argmax == frozen correct first token c; baseline was w',
                       selection_map='matcha',source_attribution='MATCHA mixes all 26 source layers; explicit source-target cells are ridge trials on the same selected prompts',
                       matplotlib=matplotlib.__version__,plot_code_sha256=sha(Path(__file__)),
                       selection_sha256=sha(ROOT/'Numerical/eval_items.json'),record_sha256=record_hashes)
    with exclusive_output(out):
        if (out/'OUTPUTS.sha256.json').exists():
            require(read_json(out/'plot_manifest.json')==plot_manifest,'Finished plot binding differs; use a new --out')
            for name,digest in read_json(out/'OUTPUTS.sha256.json').items():
                require(sha(out/name)==digest,'Changed plot output: '+name)
            print('OK: existing prompt plots verified:',out); return
        require(not out.exists(),'Partial output exists; use a fresh --out instead of overwriting')
        # Validate all original outputs using the existing, unmodified verifier.
        subprocess.run([sys.executable,'-I',str(ROOT/'Scripts/stitch.py'),'--verify-only'],check=True)
        out.mkdir(parents=True)
        atomic_json(out/'plot_manifest.json',plot_manifest)
        atomic_json(out/'selected_prompts.json',dict(total_primary_prompts=len(tasks),prompts_with_any_flip=len(eligible),
                                                    selected=selected,exploratory=True))
        write_csv(out/'selected_prompts.csv',selected)
        write_csv(out/'all_prompt_rankings.csv',[dict(rank=i+1,**r) for i,r in enumerate(ranking)])
        cells=[]
        for item in selected:
            for spec in specs:
                data=records[(spec['id'],item['item_id'])]
                base=data['baseline']['targets'][POPULATION]['margin']
                for condition,trials in data['conditions'].items():
                    for trial in trials:
                        target=trial['targets'][POPULATION]
                        cells.append(dict(rank=item['rank'],item_id=item['item_id'],map=spec['id'],
                                          gemma_source_layer=spec['source_layer'],
                                          source_interpretation='all 26, learned mixture' if spec['kind']=='matcha' else ('same as target' if spec['kind']=='same_layer' else 'single source'),
                                          ministral_target_layer=trial['layer'],condition=condition,
                                          baseline_margin=base,patched_margin=target['margin'],
                                          margin_gain=target['margin']-base,correct_token_flip=target['hit'],winner=target['winner']))
        write_csv(out/'selected_prompt_trials.csv',cells)
        draw_figures(out,selected,records,design)
        lines=['# Top prompt flips (exploratory)', '',
               f'{len(eligible)} of 133 primary prompts flipped to the frozen correct first token under MATCHA at one or more layers.',
               f'These {len(selected)} examples are ranked by successful target-layer count, then maximum margin gain among successful layers, then item ID.',
               'All 25 layers and the frozen donor controls are shown. Multiple wordings of one question can appear.', '',
               'MATCHA mixes all 26 Gemma layers. The ridge panels show actual single-source Gemma → Ministral layer trials for these same prompts; they do not identify a single source for MATCHA.',
               'Colors in the ridge panels indicate margin gain, and stars mark actual argmax flips. A positive margin against w alone does not guarantee c wins against every token.', '',
               'These selected examples do not revise the registered full-population statistics and do not establish full-answer correctness.', '',
               '| Rank | Prompt | Successful MATCHA layers | Largest margin gain among flips |', '|---|---|---:|---:|']
        lines += [f"| {r['rank']} | {r['item_id']} | {r['flip_count']}/25 | {r['max_success_margin_gain']:.3f} |" for r in selected]
        lines += ['', 'Full prompt text, original answers, token IDs, layers and control counts are in selected_prompts.csv/json.',
                  'Every saved trial for these examples, including all control donors and maps, is in selected_prompt_trials.csv.', '']
        (out/'README.md').write_text('\n'.join(lines),encoding='utf-8')
        atomic_json(out/'OUTPUTS.sha256.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='OUTPUTS.sha256.json'})
        print(f'OK: plotted {len(selected)} prompts; {len(eligible)}/133 have a MATCHA correct-token flip.')
        print('Output:',out)


if __name__=='__main__':
    main()
