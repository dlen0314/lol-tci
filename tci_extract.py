"""Extract fixed-time matched lane data, one small output file per input pair."""
import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

LANES = ('TOP', 'MIDDLE', 'JUNGLE', 'BOTTOM')
ROLES = (*LANES, 'UTILITY')
TEAMS = (100, 200)
COMMON = ('kills', 'deaths', 'assists')
FEATURES = {
    'TOP': ('cs','solo','plates',*COMMON),
    'MIDDLE': ('cs','solo','other_role_takedowns',*COMMON),
    'JUNGLE': ('jungle_cs','elite_kills','elite_assists',*COMMON),
    'BOTTOM': ('cs','wards_placed','wards_cleared',*COMMON),
}
METRICS = {'gold':'goldEarned','damage':'totalDamageDealtToChampions','xp':'champExperience'}

def extract_match(m, tl, cutoff):
    info = m['info']
    if info.get('queueId') != 420:
        return 'different_queue', None
    if info['gameDuration'] < cutoff / 1000:
        return 'short_game', None
    players = {(p['teamId'],p['teamPosition']):p for p in info['participants']}
    if len(info['participants']) != 10 or set(players) != {(s,r) for s in TEAMS for r in ROLES}:
        return 'invalid_roles', None
    by_id = {p['participantId']:p for p in players.values()}
    frames = tl['info']['frames']
    frame = min(frames, key=lambda f: abs(f['timestamp'] - cutoff), default=None)
    if frame is None or abs(frame['timestamp'] - cutoff) > 1000:
        return 'missing_snapshot', None
    snapshot = frame['timestamp']
    pf = frame['participantFrames']
    if set(map(int,pf)) != set(by_id):
        return 'invalid_frame_players', None
    counts = Counter()
    for f in frames:
        for ev in f['events']:
            if ev['timestamp'] > snapshot:
                continue
            kind = ev['type']
            k = ev.get('killerId',0)
            a = set(ev.get('assistingParticipantIds') or ())
            if kind == 'CHAMPION_KILL':
                v = ev['victimId']
                counts[k,'kills'] += 1
                counts[v,'deaths'] += 1
                counts[k,'solo'] += not a
                for pid in a:
                    counts[pid,'assists'] += 1
                for pid in a | {k}:
                    if pid in by_id and v in by_id and by_id[pid]['teamPosition'] != by_id[v]['teamPosition']:
                        counts[pid,'other_role_takedowns'] += 1
            elif kind == 'ELITE_MONSTER_KILL':
                counts[k,'elite_kills'] += 1
                for pid in a:
                    counts[pid,'elite_assists'] += 1
            elif kind == 'WARD_PLACED':
                counts[ev.get('creatorId',0),'wards_placed'] += 1
            elif kind == 'WARD_KILL':
                counts[k,'wards_cleared'] += 1
            elif kind == 'TURRET_PLATE_DESTROYED':
                counts[k,'plates'] += 1
        if f['timestamp'] > snapshot:
            break
    def value(p, name):
        pid = p['participantId']
        if name == 'cs':
            return pf[str(pid)]['minionsKilled']
        if name == 'jungle_cs':
            return pf[str(pid)]['jungleMinionsKilled']
        return counts[pid,name]
    def token(p):
        return hashlib.sha256(p['puuid'].encode()).hexdigest()
    row = {'id':m['metadata']['matchId'], 'start':info.get('gameStartTimestamp') or info['gameCreation'],
           'win':int(players[100,'TOP']['win']), 'snapshot':snapshot, 'lanes':{}}
    for lane in LANES:
        roles = (lane,'UTILITY') if lane == 'BOTTOM' else (lane,)
        blue,red = ([players[s,r] for r in roles] for s in TEAMS)
        row['lanes'][lane] = {
            'x':{k:sum(value(p,k) for p in blue)-sum(value(p,k) for p in red) for k in FEATURES[lane]},
            'y':{k:sum(p[v] for p in blue)-sum(p[v] for p in red) for k,v in METRICS.items()},
            'players':[[token(p) for p in side] for side in (blue,red)],
        }
    return 'used', row

def numbered(folder, prefix):
    return {int(m[1]):p for p in folder.glob(prefix+'_*.json') if (m:=re.fullmatch(prefix+r'_(\d+)\.json',p.name))}

def load(p):
    with p.open(encoding='utf-8-sig') as f:
        result=json.load(f)
    return result if isinstance(result,list) else [result]

def corpus(root):
    pairs={}; missing_matches=missing_timelines=0
    for folder in (root,root/'match_data'):
        m,t=numbered(folder,'match'),numbered(folder,'timeline')
        missing_matches += len(t.keys()-m.keys()); missing_timelines += len(m.keys()-t.keys())
        for n in sorted(m.keys() & t.keys()):
            if n in pairs:
                raise ValueError(f'duplicate input file number: {n}')
            pairs[n]=(m[n],t[n])
    return pairs, missing_matches, missing_timelines

def fingerprint(paths):
    return [[p.stat().st_size,p.stat().st_mtime_ns] for p in paths]

def extract(root, out, minute, start, stop, seconds):
    if minute <= 0:
        raise ValueError('minute must be positive')
    pairs,_,_=corpus(root)
    cache=out/f'cache_{minute}m'; cache.mkdir(parents=True,exist_ok=True)
    began=time.monotonic(); done=skipped=0; stats=Counter()
    for n,paths in sorted(pairs.items()):
        if n < start or n > stop:
            continue
        dest=cache/f'{n:05}.json'; mark=fingerprint(paths)
        if dest.exists():
            with dest.open(encoding='utf-8') as f:
                # Check the small first line without loading the data rows.
                old=json.loads(f.readline())
            if old.get('source')==mark and old.get('version')==2:
                skipped+=1
                continue
        matches=load(paths[0]); timelines=load(paths[1]); by_match={m['metadata']['matchId']:m for m in matches}
        tally=Counter(duplicate_matches=len(matches)-len(by_match)); seen=set(); rows=[]
        for tl in timelines:
            mid=tl['metadata']['matchId']
            if mid in seen:
                tally['duplicate_timelines']+=1
                continue
            seen.add(mid)
            if mid not in by_match:
                tally['timeline_without_match']+=1
                continue
            try:
                reason,row=extract_match(by_match[mid],tl,minute*60000)
            except (KeyError,TypeError,ValueError):
                reason,row='invalid_record',None
            tally[reason]+=1
            if row is not None:
                rows.append(row)
        tally['match_without_timeline']=len(by_match.keys()-seen)
        tmp=dest.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8') as f:
            f.write(json.dumps({'version':2,'source':mark,'counts':dict(tally)})+'\n')
            for row in rows:
                f.write(json.dumps(row,separators=(',',':'))+'\n')
        tmp.replace(dest)
        done+=1; stats.update(tally)
        if seconds and time.monotonic()-began>=seconds:
            break
    print(json.dumps({'processed_pairs':done,'already_complete':skipped,'elapsed_sec':round(time.monotonic()-began,1),'new_counts':dict(stats)}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'tci_results')
    parser.add_argument('--minute',type=int,default=20)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=999999)
    parser.add_argument('--seconds',type=float,default=0)
    args=parser.parse_args(); extract(args.root,args.out,args.minute,args.start,args.stop,args.seconds)