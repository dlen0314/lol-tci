"""Select lane targets/models on validation and report untouched latest-match results."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from tci_extract import FEATURES, LANES, METRICS, corpus, fingerprint

CANDIDATES = {'gold':('gold',), 'damage':('damage',), 'xp':('xp',),
              'gold_damage':('gold','damage'), 'gold_xp':('gold','xp')}
MODEL_NOTES={
 'Mean':'Predicts the training target mean, without using game features.',
 'Linear':'최소제곱법으로 잔차 제곱합을 최소화한다. 다른 입력이 같을 때 계수는 해당 피처 변화와 예측값 변화의 관계를 나타내며, 인과 효과가 아니다.',
 'Ridge':'Linear regression with an L2 penalty. Predictors are standardized on the training split; alpha=10 shrinks coefficients and reduces sensitivity to correlated features.',
 'RandomForest':'Averages 120 regression trees trained on bootstrap samples. Each split considers a random subset of features (80%); min_samples_leaf=20 limits small, unstable leaves.',
 'HistGradientBoosting':'피처를 히스토그램 구간으로 나눠 분할을 찾고, 이전 예측의 오차를 줄이는 트리를 순차적으로 더한다. 최대 리프 15개, 리프 최소 표본 25개, 학습률 0.08, 최대 100회로 복잡도를 제한했다.'}
RATIONALE={
 'TOP':'Lane CS measures farming; solo kills and turret plate last hits capture individual combat and structure pressure. A plate last hit is not credit for everyone who contributed.',
 'MIDDLE':'Lane CS and solo kills measure farming and direct combat. Takedowns involving victims assigned another role measure cross-role interaction, not the location of a roam.',
 'JUNGLE':'Jungle CS measures camp farming; epic-monster last hits and recorded assists measure objective involvement, not uncontested objective control.',
 'BOTTOM':'The ADC and support are summed. CS measures duo farm; wards placed and cleared capture active vision work more directly than kills alone.'}

def read_rows(root,out,minute,allow_partial):
    pairs,missing_match,missing_timeline=corpus(root)
    if not pairs:
        raise ValueError('No paired files found')
    rows={}; tally=Counter(); missing=[]; duplicate=0
    for n,paths in sorted(pairs.items()):
        src=out/f'cache_{minute}m'/f'{n:05}.json'
        if not src.exists():
            missing.append(n); continue
        with src.open(encoding='utf-8') as f:
            meta=json.loads(f.readline())
            if meta.get('version')!=2 or meta['source']!=fingerprint(paths):
                missing.append(n); continue
            tally.update(meta['counts'])
            for line in f:
                row=json.loads(line)
                if row['id'] in rows:
                    duplicate+=1
                else:
                    rows[row['id']]=row
    if (missing or missing_match or missing_timeline) and not allow_partial:
        raise ValueError(f'{len(missing)} unprocessed/stale pairs; {missing_match} missing match files, {missing_timeline} missing timeline files. Complete extraction first.')
    summary={'pairs_total':len(pairs),'pairs_read':len(pairs)-len(missing),'rows_unique':len(rows),
             'duplicate_across_pairs':duplicate,'unpaired_match_only':missing_timeline,
             'unpaired_timeline_only':missing_match,'counts':dict(tally)}
    return sorted(rows.values(),key=lambda r:(r['start'],r['id'])),summary

def build_models():
    return {'Mean':DummyRegressor(), 'Linear':make_pipeline(StandardScaler(),LinearRegression()),
     'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),
     'RandomForest':RandomForestRegressor(n_estimators=120,min_samples_leaf=20,max_features=.8,n_jobs=2,random_state=42),
     'HistGradientBoosting':HistGradientBoostingRegressor(max_leaf_nodes=15,min_samples_leaf=25,learning_rate=.08,max_iter=100,early_stopping=False,random_state=42)}

def target_array(raw,name,calibration):
    keys=CANDIDATES[name]
    indices=[list(METRICS).index(k) for k in keys]
    components=raw[:,indices]
    if len(keys)==1:
        return components[:,0], [1.0]
    train=components[calibration]
    # Signed mirror pairs have mean zero and standard deviation sqrt(mean(gap**2)).
    scales=np.sqrt(np.mean(train**2,axis=0)); scales[scales==0]=1
    return (components/scales).sum(axis=1), scales.tolist()

def report_error(y,p):
    return {'mae':float(mean_absolute_error(y,p)),'rmse':float(mean_squared_error(y,p)**.5),'r2':float(r2_score(y,p))}

def fit_model(model,x,y):
    if isinstance(model,DummyRegressor):
        return model.fit(x,y)
    return model.fit(np.concatenate([x,-x]),np.concatenate([y,-y]))

def predict_model(model,x):
    if isinstance(model,DummyRegressor):
        return model.predict(x)
    return (model.predict(x)-model.predict(-x))/2

def write_csv(p,items,fields):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields);out.writeheader();out.writerows(items)

def date(ms):
    return datetime.fromtimestamp(int(ms)/1000,timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

def train(root,out,minute,allow_partial,target_choice='gold'):
    rows,summary=read_rows(root,out,minute,allow_partial)
    if len(rows)<30:
        raise ValueError('At least 30 eligible unique matches are required.')
    times=np.array([r['start'] for r in rows]); n=len(rows)
    a,b=(int(np.searchsorted(times,times[int(n*q)])) for q in (.70,.85))
    if min(a,b-a,n-b)<3:
        raise ValueError('Not enough distinct timestamps for all splits')
    tr,va,te=slice(0,a),slice(a,b),slice(b,n); dev=slice(0,b)
    win=np.array([r['win'] for r in rows]); cutoff=[int(r['snapshot'])/60000 for r in rows]
    if len(np.unique(win[tr]))!=2:
        raise ValueError('Training split must contain both win classes')
    out.mkdir(exist_ok=True,parents=True)
    models_dir=out/'models';models_dir.mkdir(exist_ok=True)
    target_rows=[]; model_rows=[]; score_rows=[]; chosen={}
    all_score_matches=[]
    for lane in LANES:
        print(f'Comparing {lane}',flush=True)
        names=FEATURES[lane]
        x=np.array([[r['lanes'][lane]['x'][k] for k in names] for r in rows],dtype=float)
        raw=np.array([[r['lanes'][lane]['y'][k] for k in METRICS] for r in rows],dtype=float)
        cand_scores={}
        majority=int(win[tr].mean()>=.5)
        target_rows.append({'lane':lane,'candidate':'majority','validation_accuracy':float(np.mean(win[va]==majority))})
        for name in CANDIDATES:
            y,_=target_array(raw,name,tr)
            lr=make_pipeline(StandardScaler(),LogisticRegression())
            lr.fit(y[tr,None],win[tr]); acc=float(accuracy_score(win[va],lr.predict(y[va,None])))
            cand_scores[name]=acc; target_rows.append({'lane':lane,'candidate':name,'validation_accuracy':acc})
        target=(max(cand_scores,key=lambda k:(cand_scores[k],-len(CANDIDATES[k])))
                if target_choice=='auto' else target_choice)
        y,_=target_array(raw,target,tr)
        ydev,scale=target_array(raw,target,dev)
        lr=make_pipeline(StandardScaler(),LogisticRegression()).fit(ydev[dev,None],win[dev])
        validation={}
        for name,model in build_models().items():
            fit_model(model,x[tr],y[tr]); stats=report_error(y[va],predict_model(model,x[va])); validation[name]=stats
            model_rows.append({'lane':lane,'target':target,'model':name,'split':'validation',**stats})
        # The mean is a no-signal baseline, not a deployable per-side TCI model.
        winner=min((k for k in validation if k!='Mean'),key=lambda k:validation[k]['mae'])
        fitted=fit_model(build_models()[winner],x[dev],ydev[dev]); pred=predict_model(fitted,x[te])
        if not np.allclose(pred,-predict_model(fitted,-x[te])):
            raise AssertionError('side-symmetry invariant failed')
        stats=report_error(ydev[te],pred)
        baseline=fit_model(build_models()['Mean'],x[dev],ydev[dev]); base=report_error(ydev[te],baseline.predict(x[te]))
        model_rows.extend([{'lane':lane,'target':target,'model':name,'split':'test',**metrics}
                           for name,metrics in [(winner,stats),('Mean',base)]])
        chosen[lane]={'target':target,'model':winner,'validation_win_accuracy':cand_scores[target],
            'test_win_accuracy_from_final_target':float(accuracy_score(win[te],lr.predict(ydev[te,None]))),
            'test_win_majority_accuracy':float(np.mean(win[te]==int(win[dev].mean()>=.5))),
            'target_scales':scale,'test':stats,'test_mean':base,'beats_mean_test_mae':stats['mae']<base['mae']}
        joblib.dump({'model':fitted,'features':names,'target':target,'scales':scale,'minute':minute,
                     'prediction':'(model.predict(x) - model.predict(-x)) / 2'},models_dir/f'{lane}.joblib')
        # Held-out ranks are descriptive within lane; mirrored predictions make side treatment symmetric.
        margins=np.concatenate([pred,-pred]); pct=(rankdata(margins)-.5)*100/len(margins)
        by_player=defaultdict(list)
        for j,r in enumerate(rows[te]):
            for side,idx in ((0,j),(1,j+len(pred))):
                ids=r['lanes'][lane]['players'][side]
                pid=ids[0] if len(ids)==1 else hashlib.sha256('|'.join(ids).encode()).hexdigest()
                by_player[pid].append(float(pct[idx]))
                all_score_matches.append({'matchId':r['id'],'lane':lane,'side':('blue','red')[side],'predicted_gap':float(margins[idx]),'tci_percentile':float(pct[idx])})
        for key,scores in sorted(by_player.items(),key=lambda kv:-np.mean(kv[1])):
            score_rows.append({'lane':lane,'entity_hash':key,'entity_type':'duo' if lane=='BOTTOM' else 'player',
                'games':len(scores),'mean_tci_percentile':round(float(np.mean(scores)),3),
                'enough_games':int(len(scores)>=5)})
    summary.update({'minute':minute,'target_policy':target_choice,'snapshot_minutes':[min(cutoff),max(cutoff)],
      'splits':{label:{'matches':len(times[s]),'from':date(times[s][0]),'to':date(times[s][-1])}
                for label,s in [('train',tr),('validation',va),('test',te)]},'selected':chosen})
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    write_csv(out/'target_validation.csv',target_rows,['lane','candidate','validation_accuracy'])
    write_csv(out/'model_metrics.csv',model_rows,['lane','target','model','split','mae','rmse','r2'])
    write_csv(out/'tci_match_test.csv',all_score_matches,['matchId','lane','side','predicted_gap','tci_percentile'])
    write_csv(out/'tci_player_test.csv',score_rows,['lane','entity_hash','entity_type','games','mean_tci_percentile','enough_games'])
    make_report(out,summary,target_rows,model_rows,score_rows)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

def make_report(out,s,target_rows,model_rows,score_rows):
    if all(v['target']=='gold' for v in s['selected'].values()):
        from tci_gold_report import write_report
        return write_report(out,s,target_rows,model_rows,score_rows)
    return make_legacy_report(out,s,target_rows,model_rows,score_rows)

def make_legacy_report(out,s,target_rows,model_rows,score_rows):
    n=s['rows_unique']; m=s['minute']; base=s['selected']
    intro=f'''# 4대 라인 TCI 지도학습 보고서

이 실험은 TOP·MIDDLE·JUNGLE·BOTTOM마다 경기 초반 행동으로 **종료 시점의 라인 우위**를 예측하는 회귀 모델을 학습한다. BOTTOM은 ADC와 UTILITY 두 명을 합친 듀오다. 점수가 높을수록 상대 라인 대비 우위가 클 것으로 예측했다는 뜻이며, 인과적 기여도나 독립적인 개인 실력 점수는 아니다.

## 1. 데이터 및 분할

- 매치·타임라인 {s['pairs_read']:,}/{s['pairs_total']:,}개 파일 쌍에서 `matchId`가 같은 기록을 연결했다. 중복 제거 뒤 {n:,}경기를 사용했다. 입력은 `queueId=420`, 각 진영의 다섯 역할 확인, {m}분 시점 가용 여부를 기준으로 필터링했다.
- 전체 처리 요약: `{json.dumps(s['counts'],sort_keys=True)}`. 파일 간 중복 제외: {s['duplicate_across_pairs']:,}건.
- 모든 라인에서 블루 합계 − 레드 합계를 계산했다. {m}분 정각에 가장 가까운 프레임을 1초 허용 범위에서 선택했다. 실제 스냅샷은 {s['snapshot_minutes'][0]*60:.3f}–{s['snapshot_minutes'][1]*60:.3f}초이며, 이벤트도 해당 스냅샷까지 집계했다.
- 경기 시작 시간 순으로 분할하고, 같은 시각의 경기는 나누지 않았다. 테스트 경기는 후보 선정에 사용하지 않았다.

| Split | Matches | First | Last |
|---|---:|---|---|
'''
    lines=[intro.rstrip()]+[f"| {k} | {v['matches']:,} | {v['from']} | {v['to']} |" for k,v in s['splits'].items()]
    lines+=['','## 2. 타깃 선정','',
      '종료 시점의 골드, 챔피언 피해량, 경험치 격차와 두 합성 후보를 비교했다. 합성 후보는 학습 세트의 양 진영 관점(±격차)으로 표준편차를 계산하여 나눈 뒤 동등 가중치로 합산했다. 단위 차이를 줄이지만 개별 지표 정보가 보존되는 것은 아니다. 각 후보 한 개를 넣은 동일한 로지스틱 회귀로 검증 승패 정확도를 비교했다. 동률이면 단일 지표를 우선했다. 이는 종료 지표와 승패의 연관성 평가이며, 경기 중 승패 예측 정확도가 아니다.', '',
      '| Lane | Majority | Gold | Damage | XP | Gold+Damage | Gold+XP | Selected | Test (selected / majority) |',
      '|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for lane in LANES:
        this={r['candidate']:r['validation_accuracy'] for r in target_rows if r['lane']==lane}; q=base[lane]
        cells=' | '.join(f'{this[k]:.2%}' for k in ('majority',*CANDIDATES))
        lines.append(f"| {lane} | {cells} | {q['target']} | {q['test_win_accuracy_from_final_target']:.2%} / {q['test_win_majority_accuracy']:.2%} |")
    lines+=['','## 3. 피처 정의와 근거','','입력은 모두 상대 대비 누적 격차다. 타깃 후보의 골드·챔피언 피해량·경험치와 그 파생 통계(레벨 등)는 모든 모델의 입력에서 제외했다. 경제와 교전 피처의 상관관계는 허용하지만 타깃 자체는 재사용하지 않았다. 아래 사유는 도메인 가설이며 인과관계의 증거가 아니다.','','| Lane | Features | Domain rationale |','|---|---|---|']
    for lane in LANES:
        lines.append(f"| {lane} | {', '.join(FEATURES[lane])} | {RATIONALE[lane]} |")
    lines+=['','## 4. 회귀 모델과 성능','',
      '검증 MAE로 모델을 선정하고 학습+검증에 재학습한 뒤 최신 테스트 경기에서 선정 모델과 평균 기준선을 비교했다. 학습 시 진영을 뒤집은 (−X, −y)도 포함했고, 예측을 (f(X)−f(−X))/2로 정의해 진영을 바꾸면 부호만 바뀌게 했다. 피처 스케일링은 학습 데이터에서만 적합했다. MAE/RMSE의 단위는 라인별 선택 타깃에 따라 다르므로 라인 간 수치를 직접 비교하지 않는다.','','| Lane | Stage | Model | MAE | RMSE | R² |','|---|---|---|---:|---:|---:|']
    lines += [f"| {r['lane']} | {r['split']} | {r['model']} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['r2']:.3f} |" for r in model_rows]
    lines+=['','선정 모델과 기준선의 방법론:','']
    for name in dict.fromkeys(['Mean']+[r['model'] for r in base.values()]):
        lines.append(f'- **{name}:** {MODEL_NOTES[name]}')
    failed=[k for k,v in base.items() if not v['beats_mean_test_mae']]
    if failed:
        lines+=['',f"**주의:** {', '.join(failed)}은 최종 테스트 MAE에서 평균 기준선을 이기지 못했다. 이 라인의 점수를 실력 평가에 사용하지 않는 것을 권장한다."]
    lines+=['','## 5. TCI 활용과 한계','',
      '테스트 경기 예측을 같은 라인의 양 진영 예측 분포에서 백분위(0–100)로 표시했다. 소환사 또는 봇 듀오별로 백분위 평균과 경기 수를 함께 계산하고, 5경기 미만은 해석을 보류하도록 표시했다. 다섯 경기 요건은 통계적 신뢰성을 보장하지 않는 최소 안내 기준이다.', '',
      '| Lane | Entity | With ≥5 test games |','|---|---|---:|']
    for lane in LANES:
        count=sum(r['enough_games'] for r in score_rows if r['lane']==lane)
        lines.append(f"| {lane} | {'ADC–Support duo' if lane=='BOTTOM' else 'Player'} | {count:,} |")
    lines+=['',
      '챔피언·매치업·패치·티어·팀원 효과를 통제하지 않았으며 동일 플레이어가 서로 다른 경기에 등장할 수 있다. 신규 소환사로의 일반화나 티어 판별력은 별도의 검증이 필요하다. 테스트 분포 백분위는 이 실험을 설명하는 값으로, 운영에서는 고정된 과거 분포를 쓰는 것이 적절하다.', '',
      '## 6. 재현 방법','', 'Python 환경에서 numpy, scipy, scikit-learn, joblib, threadpoolctl을 설치하고 프로젝트 폴더에서 실행한다.','',
      '```powershell',f'python tci_extract.py --minute {m}',f'python tci_train.py --minute {m}','```','',
      '입력은 루트 및 `match_data/`의 `match_N.json` / `timeline_N.json`이다. 출력은 `tci_results/`에 저장된다. GitHub에는 코드와 이 보고서만 올리고 원본 JSON, 캐시, 선수 식별자 해시가 포함된 결과는 올리지 않는다.', '',
      '데이터 구조 참고: [Riot Games Match-V5 API](https://developer.riotgames.com/apis#match-v5). 피처 해석은 이 API의 기록 항목에 근거한 분석 가설이다.','']
    if m == 20:
        lines += [
            '',
            '## 7. 최종 관측 시점을 20분으로 변경한 근거',
            '',
            '동일 경기와 동일 모델 설정으로 10분·15분·20분을 비교한 결과, '
            '네 라인 모두 20분에서 종료 경험치 격차의 테스트 예측 오차가 가장 낮았다. '
            '이에 최종 기준을 20분으로 변경하고, 20분 입력에서 검증 MAE를 기준으로 '
            '모델을 다시 선정했다. MIDDLE은 선형회귀에서 히스토그램 그래디언트 부스팅으로 변경됐다.',
            '',
            '이 시점 선택에는 이미 관찰한 테스트 결과가 사용됐다. 따라서 아래 성능은 '
            '관측 시점까지 독립적으로 고른 새 테스트 검증이 아닌 탐색적 후속 결과다. '
            '최종 확증에는 별도의 미사용 데이터가 필요하다. 20분은 이번 세 후보 중 '
            '종료 성과 예측 오차가 가장 낮았던 시점이며, 순수 라인전 평가에 가장 '
            '적합하거나 모든 시점 중 최적이라고 입증한 것은 아니다.',
            '',
            '실험 기록: `TIME_COMPARISON.md`. 이전 15분 모델과 결과는 '
            '`archive_15m/`에 보관했다. 현재 `models/`와 TCI CSV는 20분 기준이다.',
        ]
    (out/'TCI_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'tci_results')
    parser.add_argument('--minute',type=int,default=20)
    parser.add_argument('--target',choices=['auto',*CANDIDATES],default='gold')
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        train(args.root,args.out,args.minute,args.allow_partial,args.target)