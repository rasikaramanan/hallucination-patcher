"""Registered, question-balanced Mode A analysis. CPU only; never alters runs.

Uses the frozen population, layer sets and contrasts. Code is implemented after
collection; scientific choices come from Numerical/design.json, not the results.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_states import atomic_json, exclusive_output, read_json, require, sha
from stitch import REPAIR_CONDITIONS, read_record, record_path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('hit', 'winner_w', 'winner_other', 'margin', 'margin_change',
           'replacement_norm', 'injected_norm', 'norm_ratio')


def mean(values):
    values = list(values)
    require(bool(values), 'Cannot average an empty population')
    # Undefined diagnostics propagate rather than quietly dropping questions.
    return None if any(v is None for v in values) else math.fsum(values) / len(values)


def percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def resamples(questions, draws=2000, seed=42):
    require(questions == sorted(set(questions)) and bool(questions), 'Questions must be unique and sorted')
    rng = random.Random(seed)
    samples = [[rng.randrange(len(questions)) for _ in questions] for _ in range(draws)]
    return samples


def estimate(values, samples):
    """One equal weight per question; paired contrasts pass paired differences."""
    require(all(math.isfinite(v) for v in values), 'Non-finite statistic')
    n = len(values)
    draws = sorted(math.fsum(values[i] * count for i, count in sample) / n for sample in samples)
    return dict(estimate=mean(values), ci_low=percentile(draws, .025), ci_high=percentile(draws, .975))


def question_cells(records):
    """Average prompt items within each question before any inference."""
    cells = defaultdict(list)
    for record in records:
        task, spec = record['task'], record['descriptor']
        baseline = record['baseline']
        require(baseline['top_token'] == (task['wrong_token_id'] if task['kind'] == 'repair'
                else task['correct_tokens']['map_noop']), 'Wrong saved baseline')
        native = {t['layer']: t for t in record['conditions'].get('self', [])}
        for condition, trials in record['conditions'].items():
            for trial in trials:
                layer = trial['layer']
                norm, injected = trial['replacement_norm'], trial['injected_norm']
                require(math.isfinite(norm) and math.isfinite(injected) and min(norm, injected) >= 0,
                        'Invalid replacement norm')
                native_norm = native[layer]['injected_norm'] if native else None
                for population, target in trial['targets'].items():
                    b = baseline['targets'][population]
                    if condition == 'self':
                        require(trial['top_token'] == baseline['top_token'] and target == b,
                                'Saved self differs from baseline scoring')
                    margin = target['margin']
                    require(margin is None or math.isfinite(margin), 'Non-finite margin')
                    row = dict(hit=int(target['hit']), winner_w=int(target['winner'] == 'w'),
                               winner_other=int(target['winner'] == 'other'), margin=margin,
                               margin_change=None if margin is None else margin - b['margin'],
                               replacement_norm=norm, injected_norm=injected,
                               norm_ratio=None if not native_norm else injected / native_norm)
                    identity = (population, spec['id'], condition, layer, task['question_id'])
                    cells[identity].append(row)
    return {identity: dict(n_items=len(rows), **{m: mean(r[m] for r in rows) for m in METRICS})
            for identity, rows in cells.items()}


def summarize(cells, specs, questions, samples):
    layers, averages, contrasts, question_rows = [], [], [], []
    for identity, value in sorted(cells.items()):
        population, model, condition, layer, question = identity
        question_rows.append(dict(population=population, map=model, condition=condition,
                                  layer=layer, question_id=question, **value))
    for population, qids in questions.items():
        for spec in specs:
            conditions = REPAIR_CONDITIONS if population != 'map_noop' else ('map_noop',)
            for condition in conditions:
                vectors = {}
                for layer in spec['target_layers']:
                    rows = [cells[(population, spec['id'], condition, layer, q)] for q in qids]
                    vectors[layer] = [r['hit'] for r in rows]
                    layers.append(dict(population=population, map=spec['id'], condition=condition,
                                       layer=layer, n_questions=len(qids), n_items=sum(r['n_items'] for r in rows),
                                       **estimate(vectors[layer], samples[population]),
                                       **{m:mean(r[m] for r in rows) for m in METRICS if m != 'hit'}))
                all_layers = spec['target_layers']
                vector = [mean(vectors[layer][i] for layer in all_layers) for i in range(len(qids))]
                averages.append(dict(population=population, map=spec['id'], condition=condition,
                                     layers=all_layers, n_questions=len(qids),
                                     **estimate(vector, samples[population])))
            if population == 'map_noop':
                continue
            for control in ('gemma_wrong', 'shuffled'):
                by_layer = {}
                for layer in spec['target_layers']:
                    by_layer[layer] = [cells[(population,spec['id'],'gemma_right',layer,q)]['hit']
                                       - cells[(population,spec['id'],control,layer,q)]['hit'] for q in qids]
                    contrasts.append(dict(population=population, map=spec['id'],
                                          contrast='gemma_right - ' + control, layer=layer,
                                          confirmatory=False, n_questions=len(qids),
                                          **estimate(by_layer[layer], samples[population])))
                vector = [mean(by_layer[layer][i] for layer in spec['target_layers']) for i in range(len(qids))]
                contrasts.append(dict(population=population, map=spec['id'],
                                      contrast='gemma_right - ' + control, layer='average',
                                      confirmatory=(population == 'primary' and spec['id'] == 'matcha'),
                                      n_questions=len(qids), **estimate(vector, samples[population])))
    return layers, averages, contrasts, question_rows


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(out, layers, contrasts, reference):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'svg.fonttype':'none', 'savefig.bbox':'tight'})
    colors = dict(gemma_right='#1565a9', gemma_wrong='#c46a23', shuffled='#853d96',
                  random='#74812a', self='#686868', map_noop='#1565a9')
    labels = dict(gemma_right='Gemma correct', gemma_wrong='Gemma wrong', shuffled='Shuffled',
                  random='Random, norm matched', self='Native self')
    def select(pop, model, condition):
        return sorted((r for r in layers if r['population']==pop and r['map']==model and r['condition']==condition),
                      key=lambda r:r['layer'])
    def save(fig, name):
        fig.savefig(out/(name+'.png'), dpi=220)
        fig.savefig(out/(name+'.svg'))
        plt.close(fig)
    def axes_style(ax, ylabel):
        ax.set(xlabel='Ministral block output (layer)', ylabel=ylabel, xticks=[1,5,10,15,20,25])
        ax.grid(axis='y', alpha=.18)
    fig, axes = plt.subplots(1,2,figsize=(12,4.4),sharey=True)
    for ax, model in zip(axes, ('matcha','same_layer')):
        for condition in REPAIR_CONDITIONS:
            rows=select('primary',model,condition)
            x=[r['layer'] for r in rows]
            ax.plot(x,[r['estimate'] for r in rows],color=colors[condition],label=labels[condition],lw=1.7)
            if condition=='gemma_right':
                ax.fill_between(x,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=colors[condition],alpha=.13)
        x=list(range(1,26))
        ax.plot(x,[reference[str(i)] for i in x],ls='--',color='#999999',label='Within-Ministral; different cohort',lw=1.2)
        axes_style(ax,'Correct first-token rate')
        ax.set_title('MATCHA' if model=='matcha' else 'Same-layer map')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(-.025,1.025)
    axes[1].legend(fontsize=8,loc='upper left')
    fig.suptitle('Primary repair set: 133 prompts, 77 equally weighted questions')
    fig.tight_layout()
    save(fig,'repair_by_layer')
    fig,ax=plt.subplots(figsize=(8,4.3))
    for name,color in (('gemma_right - gemma_wrong',colors['gemma_wrong']),('gemma_right - shuffled',colors['shuffled'])):
        rows=sorted((r for r in contrasts if r['population']=='primary' and r['map']=='matcha'
                     and r['contrast']==name and r['layer']!='average'),key=lambda r:r['layer'])
        x=[r['layer'] for r in rows]
        ax.plot(x,[r['estimate'] for r in rows],label=name.replace('_',' '),color=color)
        ax.fill_between(x,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=color,alpha=.14)
    ax.axhline(0,color='#555555',lw=.8)
    axes_style(ax,'Paired hit-rate difference')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title('MATCHA: per-layer contrasts are descriptive; bands are nominal 95% CIs')
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig,'matcha_contrasts')
    fig,ax=plt.subplots(figsize=(8,4.3))
    for model,color,label in (('matcha','#1565a9','MATCHA'),('same_layer','#c46a23','Same-layer map')):
        rows=select('map_noop',model,'map_noop')
        x=[r['layer'] for r in rows]
        ax.plot(x,[r['estimate'] for r in rows],label=label,color=color)
        ax.fill_between(x,[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=color,alpha=.13)
    axes_style(ax,'Original correct first-token survival')
    ax.set(ylim=(-.025,1.025),title='Both-correct check: 500 prompts, 275 equally weighted questions')
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend()
    fig.tight_layout(); save(fig,'noop_survival')
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,model in zip(axes,('matcha','same_layer')):
        rows=select('primary',model,'gemma_right')
        ax.stackplot([r['layer'] for r in rows],*[ [r[field] for r in rows]
                     for field in ('estimate','winner_w','winner_other')],
                     labels=['Correct token c','Original wrong token w','Other token'],
                     colors=['#277da8','#d38445','#c5c8cd'])
        axes_style(ax,'Question-balanced share')
        ax.set(ylim=(0,1),title='MATCHA' if model=='matcha' else 'Same-layer map')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(fontsize=8,loc='upper left')
    fig.tight_layout(); save(fig,'whose_token_wins')
    sources=[8,12,15,16,18,22]; targets=[12,16,18,20,23,24]
    grids=[]
    for condition in ('gemma_right','gemma_wrong','shuffled'):
        grids.append([[next(r['estimate'] for r in select('primary',f'ridge_s{s:02d}',condition) if r['layer']==t)
                       for t in targets] for s in sources])
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.2))
    for j,(ax,title) in enumerate(zip(axes,('Correct donor hit rate','Correct minus wrong donor','Correct minus shuffled'))):
        grid=grids[0] if j==0 else [[a-b for a,b in zip(x,y)] for x,y in zip(grids[0],grids[j])]
        limit=max(abs(v) for row in grid for v in row) or .01
        image=ax.imshow(grid,origin='upper',aspect='auto',cmap='Blues' if j==0 else 'RdBu_r',
                        vmin=0 if j==0 else -limit,vmax=limit)
        for a,row in enumerate(grid):
            for b,value in enumerate(row):
                ax.text(b,a,f'{100*value:.1f}',ha='center',va='center',fontsize=8,
                        color='white' if (abs(value)>.6*limit) else 'black')
        ax.set(xticks=range(6),xticklabels=targets,yticks=range(6),yticklabels=sources,
               xlabel='Ministral target layer',ylabel='Gemma source layer',title=title)
        fig.colorbar(image,ax=ax,shrink=.7,format=PercentFormatter(1))
    fig.suptitle('Registered ridge grid; descriptive comparison only')
    fig.tight_layout(); save(fig,'ridge_grid')
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,model in zip(axes,('matcha','same_layer')):
        for condition in ('gemma_right','gemma_wrong','shuffled','random'):
            rows=select('primary',model,condition)
            ax.plot([r['layer'] for r in rows],[r['norm_ratio'] for r in rows],
                    color=colors[condition],label=labels[condition])
        ax.axhline(1,ls='--',color='#888888',lw=1)
        axes_style(ax,'Injected / native residual L2 norm')
        ax.set_title('MATCHA' if model=='matcha' else 'Same-layer map')
    axes[1].legend(fontsize=8)
    fig.tight_layout(); save(fig,'norm_ratios')


def report_text(summary):
    lines=['# Mode A: first-token activation replacement', '',
           'Completed run: 133 repair prompts / 77 questions; 500 both-correct prompts / 275 questions.',
           'All 5,064 map-target records and 100,190 trials passed the frozen integrity verifier.', '',
           '## Confirmatory MATCHA result', '',
           'Each question has equal weight. Prompt items and layers 1–25 are averaged within question.',
           'Intervals are nominal 95% percentile question-bootstrap intervals (2,000 draws, seed 42).', '',
           '| Paired contrast | Difference (percentage points) | 95% CI |', '|---|---:|---:|']
    for row in summary['confirmatory']:
        lines.append(f"| {row['contrast']} | {100*row['estimate']:.2f} | [{100*row['ci_low']:.2f}, {100*row['ci_high']:.2f}] |")
    lines += ['', '## Layer averages', '', '| Map | Correct donor hit rate | Both-correct token survival |', '|---|---:|---:|']
    for model in ('matcha','same_layer'):
        a=next(r for r in summary['layer_averages'] if r['population']=='primary' and r['map']==model and r['condition']=='gemma_right')
        b=next(r for r in summary['layer_averages'] if r['population']=='map_noop' and r['map']==model)
        lines.append(f"| {model} | {100*a['estimate']:.2f}% | {100*b['estimate']:.2f}% |")
    lines += ['', '## Interpretation limits', '',
              '- These are first-token hits against the frozen target token, not full-answer exact match.',
              '- Best layers and ridge cells are descriptive; no layer was selected for the confirmatory result.',
              '- Per-layer bands are nominal pointwise intervals, without familywise correction.',
              '- The within-Ministral reference uses a different cohort and is contextual, not an upper bound.',
              '- Native self replacement leaves logits exactly unchanged. Maps and normalization were fitted on LIMA only.',
              '- A surviving alternative token is not scored as a repair unless it equals the frozen correct token c.',
              '- Post-collection analysis code implements the already committed statistical design; it does not change it.',
              '- Norm ratios use each repair prompt’s freshly captured native self-state norm. No-op norm ratios are undefined in the saved record and remain blank.', '',
              'Detailed outputs: analysis.json, per_layer.csv, contrasts.csv, layer_averages.csv, question_means.csv, and figures/*.png / *.svg.', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'Runs/stitching/mode_a')
    parser.add_argument('--out',type=Path,default=ROOT/'Numerical/mode_a_analysis')
    args=parser.parse_args()
    run,out=args.run.resolve(),args.out.resolve()
    require(run== (ROOT/'Runs/stitching/mode_a').resolve(), 'This analysis is for the registered main run only')
    subprocess.run([sys.executable,'-I',str(ROOT/'Scripts/stitch.py'),'--verify-only'],check=True)
    design=read_json(ROOT/'Numerical/design.json')
    policy=design['analysis']; boot=policy['bootstrap']
    require((boot['draws'],boot['seed'])==(2000,42),'Unexpected bootstrap specification')
    manifest=read_json(run/'run_manifest.json'); binding=sha(run/'run_manifest.json')
    require(not manifest['pilot'] and not manifest['include_secondary'],'Expected full main population')
    for name,digest in manifest['source_sha256'].items():
        require(sha(ROOT/name)==digest,'Run-bound source changed: '+name)
    inputs={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in
            [run/'run_manifest.json',run/'summary.json',ROOT/'Numerical/design.json',
             ROOT/'Inputs/ministral/patching_analysis.json',ROOT/'Scripts/analyze_stitching.py']}
    import matplotlib
    analysis_manifest=dict(schema_version=1,run_manifest_sha256=binding,policy=policy,
                           input_sha256=inputs,python=platform.python_version(),matplotlib=matplotlib.__version__,
                           implementation_timing='Analysis implemented after collection, following preregistered design',
                           bootstrap_rng='random.Random(42); Q calls to randrange(Q) per draw; sorted question IDs; separate stream per population')
    with exclusive_output(out):
        if (out/'analysis.json').exists():
            require(read_json(out/'analysis_manifest.json')==analysis_manifest,'Finished analysis binding differs; use a new --out')
            for name,digest in read_json(out/'OUTPUTS.sha256.json').items():
                require(sha(out/name)==digest,'Corrupt analysis artifact: '+name)
            print('OK: finished analysis verified; nothing overwritten.'); return
        require(not out.exists(),'Partial analysis directory exists; use a new --out for a fresh analysis')
        out.mkdir(parents=True)
        atomic_json(out/'analysis_manifest.json',analysis_manifest)
        records=[read_record(record_path(run,spec,task),task,spec,binding)
                 for spec in manifest['descriptors'] for task in manifest['tasks']]
        question_ids={'primary':sorted({t['question_id'] for t in manifest['tasks'] if t['kind']=='repair'}),
                      'map_noop':sorted({t['question_id'] for t in manifest['tasks'] if t['kind']=='noop'})}
        require((len(question_ids['primary']),len(question_ids['map_noop']))==(77,275),'Wrong question counts')
        samples={}
        for population,qids in question_ids.items():
            draws=resamples(qids,boot['draws'],boot['seed'])
            atomic_json(out/f'bootstrap_{population}.json',dict(question_ids=qids,indices=draws))
            samples[population]=[list(Counter(draw).items()) for draw in draws]
        print('Computing paired question-bootstrap intervals...',flush=True)
        layers,averages,contrasts,qrows=summarize(question_cells(records),manifest['descriptors'],question_ids,samples)
        best={}
        for spec in manifest['descriptors']:
            rows=[r for r in layers if r['population']=='primary' and r['map']==spec['id'] and r['condition']=='gemma_right']
            peak=max(r['estimate'] for r in rows)
            best[spec['id']]=dict(hit_rate=peak,layers=[r['layer'] for r in rows if r['estimate']==peak],interpretation='descriptive only')
        ridge=[r for r in layers if r['population']=='primary' and r['map'].startswith('ridge_') and r['condition']=='gemma_right']
        maximum=max(r['estimate'] for r in ridge)
        summary=dict(complete=True,run_manifest_sha256=binding,policy=policy,
                     confirmatory=[r for r in contrasts if r['confirmatory']],layer_averages=averages,
                     best_layers_descriptive=best,
                     ridge_best_cells_descriptive=[r for r in ridge if r['estimate']==maximum],
                     ridge_predeclared_focus_cells=[r for r in ridge if r['map'] in ('ridge_s15','ridge_s16') and r['layer'] in (23,24)],
                     undefined_norm_ratio_reason='No-op records do not publish native norms; zero native norms also yield null, never silently dropped',
                     n_records=len(records),n_trials=read_json(run/'summary.json')['recorded_trials'])
        for name,rows in (('per_layer.csv',layers),('layer_averages.csv',averages),('contrasts.csv',contrasts),('question_means.csv',qrows)):
            write_csv(out/name,rows)
        (out/'figures').mkdir()
        reference=read_json(ROOT/'Inputs/ministral/patching_analysis.json')['hit_rate_by_layer_question_balanced']['repair']
        figures(out/'figures',layers,contrasts,reference)
        (out/'REPORT.md').write_text(report_text(summary),encoding='utf-8')
        atomic_json(out/'analysis.json',summary)
        atomic_json(out/'OUTPUTS.sha256.json',{str(p.relative_to(out)).replace('\\','/'):sha(p)
                                             for p in sorted(out.rglob('*')) if p.is_file() and p.name!='OUTPUTS.sha256.json'})
        print(json.dumps(summary['confirmatory'],indent=2))
        print('OK: registered Mode A analysis complete:',out)


if __name__=='__main__':
    main()
