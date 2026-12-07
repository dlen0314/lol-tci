"""Matched-cohort time ablation. Existing target, features and model types are fixed."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits
from tci_extract import corpus, fingerprint, load, extract_match, LANES, FEATURES
from tci_train import read_rows, build_models, fit_model, predict_model, report_error, write_csv
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'tci_results'
TIMES=(10,15,20)

def extract_times(start,stop):
    pairs,_,_=corpus(ROOT); completed=0
    for n,paths in sorted(pairs.items()):
        if not start<=n<=stop: continue
        mark=fingerprint(paths); pending=[]
        for minute in (10,20):
            dest=OUT/f'cache_{minute}m'/f'{n:05}.json'
            if dest.exists():
                with dest.open(encoding='utf-8') as f: old=json.loads(f.readline())
                if old.get('version')==2 and old.get('source')==mark: continue
            dest.parent.mkdir(exist_ok=True,parents=True); pending.append((minute,dest))
        if not pending: continue
        matches=load(paths[0]); timelines=load(paths[1]); by_id={m['metadata']['matchId']:m for m in matches}
        for minute,dest in pending:
            counts=Counter(duplicate_matches=len(matches)-len(by_id)); rows=[]; seen=set()
            for tl in timelines:
                mid=tl['metadata']['matchId']
                if mid in seen: counts['duplicate_timelines']+=1; continue
                seen.add(mid)
                if mid not in by_id: counts['timeline_without_match']+=1; continue
                try: reason,row=extract_match(by_id[mid],tl,minute*60000)
                except (KeyError,TypeError,ValueError): reason,row='invalid_record',None
                counts[reason]+=1
                if row: rows.append(row)
            counts['match_without_timeline']=len(by_id.keys()-seen)
            tmp=dest.with_suffix('.tmp')
            with tmp.open('w',encoding='utf-8') as f:
                f.write(json.dumps({'version':2,'source':mark,'counts':dict(counts)})+'\n')
                for row in rows: f.write(json.dumps(row,separators=(',',':'))+'\n')
            tmp.replace(dest)
        completed+=1
    print(json.dumps({'completed_pairs':completed,'range':[start,stop]}),flush=True)

def compare():
    data={}; summaries={}
    for minute in TIMES:
        rows,summaries[minute]=read_rows(ROOT,OUT,minute,False)
        data[minute]={r['id']:r for r in rows}
    common=set.intersection(*(set(d) for d in data.values()))
    ordered=sorted(common,key=lambda k:(data[15][k]['start'],k))
    times=np.array([data[15][k]['start'] for k in ordered]); n=len(ordered)
    a,b=(int(np.searchsorted(times,times[int(n*q)])) for q in (.7,.85))
    assert min(a,b-a,n-b)>2
    tr,va,te,dev=slice(0,a),slice(a,b),slice(b,n),slice(0,b)
    selected=json.loads((OUT/'archive_15m'/'summary.json').read_text(encoding='utf-8'))['selected']
    metrics=[]; comparisons=[]; spans={}; predictions={}; reference_y={}
    for lane in LANES:
        assert selected[lane]['target']=='xp'
        y=np.array([data[15][k]['lanes'][lane]['y']['xp'] for k in ordered],float)
        for minute in TIMES:
            assert np.array_equal(y,[data[minute][k]['lanes'][lane]['y']['xp'] for k in ordered])
            assert all(abs(data[minute][k]['snapshot']-minute*60000)<=1000 for k in ordered)
        model_name=selected[lane]['model']
        for minute in TIMES:
            x=np.array([[data[minute][k]['lanes'][lane]['x'][f] for f in FEATURES[lane]] for k in ordered],float)
            model=fit_model(build_models()[model_name],x[tr],y[tr]); pv=predict_model(model,x[va])
            metrics.append({'lane':lane,'minute':minute,'model':model_name,'split':'validation',**report_error(y[va],pv)})
            model=fit_model(build_models()[model_name],x[dev],y[dev]); pt=predict_model(model,x[te])
            assert np.allclose(pt,-predict_model(model,-x[te]))
            predictions[lane,minute]=pt; reference_y[lane]=y[te]
            metrics.append({'lane':lane,'minute':minute,'model':model_name,'split':'test',**report_error(y[te],pt)})
        for label,s in [('validation',va),('test',te)]:
            train=tr if label=='validation' else dev
            metrics.append({'lane':lane,'minute':0,'model':'Mean','split':label,**report_error(y[s],np.full(len(y[s]),y[train].mean()))})
        # Paired, match-level bootstrap: positive delta means the later time has lower MAE.
        rng=np.random.default_rng(42)
        for early,late in ((10,15),(15,20)):
            delta=np.abs(y[te]-predictions[lane,early])-np.abs(y[te]-predictions[lane,late])
            means=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(2000)])
            lo,hi=np.quantile(means,[.025,.975])
            comparisons.append({'lane':lane,'early':early,'late':late,'mae_reduction':float(delta.mean()),'ci_low':float(lo),'ci_high':float(hi)})
        print(lane,'done',flush=True)
    for minute in TIMES:
        snaps=[data[minute][k]['snapshot']/1000 for k in ordered];spans[minute]=[min(snaps),max(snaps)]
    summary={'eligible_by_time':{str(k):len(v) for k,v in data.items()},'common_matches':n,'train':a,'validation':b-a,'test':n-b,
             'target':'final XP gap','models_fixed_from_15min':{k:v['model'] for k,v in selected.items()},'snapshot_seconds':spans,
             'paired_bootstrap':comparisons,'limitations':['Exploratory follow-up: test period and 15min model types were already examined in the original experiment.','Only games with all three snapshots are compared; results do not describe early-ending games.','Paired bootstrap samples matches independently and does not account for recurring players.','Later snapshots have more information and less time remaining until the target; lower error alone does not establish the best early evaluation point.']}
    write_csv(OUT/'time_comparison_metrics.csv',metrics,['lane','minute','model','split','mae','rmse','r2'])
    (OUT/'time_comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines=['# 10 / 15 / 20 minute TCI comparison','',f'Common cohort: {n:,} games. Train {a:,}; validation {b-a:,}; test {n-b:,}.', '',
           'Target: final lane XP gap. Features and model settings are fixed across observation times. BOTTOM includes ADC and support.', '',
           '| Lane | Model | 10m test MAE | 15m test MAE | 20m test MAE | Mean baseline MAE |',
           '|---|---|---:|---:|---:|---:|']
    for lane in LANES:
        r={v['minute']:v for v in metrics if v['lane']==lane and v['split']=='test'}
        cells=' | '.join(f"{r[t]['mae']:.2f}" for t in (*TIMES,0))
        lines.append(f"| {lane} | {selected[lane]['model']} | {cells} |")
    lines += ['', '## Paired change in test absolute error','', 'Positive reductions mean the later snapshot is more accurate. 95% percentile intervals use 2,000 match-level bootstrap resamples.', '',
              '| Lane | Comparison | MAE reduction | 95% interval |','|---|---|---:|---:|']
    for r in comparisons: lines.append(f"| {r['lane']} | {r['early']} to {r['late']} | {r['mae_reduction']:.2f} | [{r['ci_low']:.2f}, {r['ci_high']:.2f}] |")
    lines += ['', '## Scope and interpretation','']+['- '+s for s in summary['limitations']]
    lines += ['', 'Choose 15 minutes as an early-information versus accuracy compromise only if its error reduction over 10 minutes is useful. Do not claim that 15 minutes is the most accurate if 20 minutes performs better.', '',
              'Reproduce: python tci_time_compare.py --extract, then python tci_time_compare.py --compare. Existing original report and saved 15-minute models are not replaced.','']
    (OUT/'TIME_COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--extract',action='store_true');p.add_argument('--compare',action='store_true');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=999999);a=p.parse_args()
    if a.extract: extract_times(a.start,a.stop)
    if a.compare:
        with threadpool_limits(limits=2):compare()