import json

def get_default_match_data(match, timeline, challengers):
    data = {}

    # 게임의 기본정보
    data["matchId"] = match["metadata"]["matchId"]
    data["gameDurationSec"] = match["info"]["gameDuration"]
    data["numFrames"] = len(timeline["info"]["frames"])
    tmp_teamId = match["info"]["participants"][0]["teamId"]
    tmp_win    = match["info"]["participants"][0]["win"]
    data["blueWin"] = tmp_win if tmp_teamId == 100 else (not tmp_win)

    # 데이터 틀 초기화
    lanes = ["TOP", "MIDDLE", "JUNGLE", "BOTTOM"]
    for lane in lanes:
        data[lane] = {"blue": {"feature": {}}, "red": {"feature": {}}}
    data["BOTTOM"]["blue"]["participantId"] = {}
    data["BOTTOM"]["blue"]["challengerPuuid"] = {}
    data["BOTTOM"]["red"]["participantId"] = {}
    data["BOTTOM"]["red"]["challengerPuuid"] = {}

    # lane별 기본정보 (participantId, challengerPuuid, teamId)
    for p in match["info"]["participants"]:
        team = p["teamId"]
        side = "blue" if team == 100 else "red"
        pos = p["teamPosition"]
        pid = p["participantId"]
        puid = p["puuid"]
        is_chall = puid in challengers
        chall = puid if is_chall else None

        if pos == "TOP":
            data["TOP"][side]["teamId"] = team
            data["TOP"][side]["participantId"] = pid
            data["TOP"][side]["challengerPuuid"] = chall
        elif pos == "MIDDLE":
            data["MIDDLE"][side]["teamId"] = team
            data["MIDDLE"][side]["participantId"] = pid
            data["MIDDLE"][side]["challengerPuuid"] = chall
        elif pos == "JUNGLE":
            data["JUNGLE"][side]["teamId"] = team
            data["JUNGLE"][side]["participantId"] = pid
            data["JUNGLE"][side]["challengerPuuid"] = chall
        elif pos == "BOTTOM":
            data["BOTTOM"][side]["teamId"] = team
            data["BOTTOM"][side]["participantId"]["ADC"] = pid
            data["BOTTOM"][side]["challengerPuuid"]["ADC"] = chall
        elif pos == "UTILITY":
            data["BOTTOM"][side]["teamId"] = team
            data["BOTTOM"][side]["participantId"]["SPT"] = pid
            data["BOTTOM"][side]["challengerPuuid"]["SPT"] = chall
        else:
            print(f"Something error: {pos}")

    return data

def get_lane_pids(data, lane, side):
    # BOTTOM은 {"ADC": pid, "SPT": pid} 딕셔너리이므로 리스트로 통일
    pid = data[lane][side]["participantId"]
    return list(pid.values()) if isinstance(pid, dict) else [pid]

# 라인별로 사용할 피처 (골드는 타겟이므로 입력에서 제외)
LANE_FEATS = {
    "TOP":    ["xp", "level", "cs", "dmgChamp", "dmgTaken", "kills", "deaths", "assists", "solo"],
    "MIDDLE": ["xp", "level", "cs", "dmgChamp", "dmgTaken", "kills", "deaths", "assists", "solo"],
    "JUNGLE": ["xp", "level", "jungleCs", "dmgChamp", "dmgTaken", "kills", "deaths", "assists", "elite"],
    "BOTTOM": ["xp", "level", "cs", "dmgChamp", "dmgTaken", "kills", "deaths", "assists"],
}

def get_side_cum(timeline, pids):
    # 한 진영(BOTTOM은 ADC+SPT)의 분 단위 '누적' 값을 구한다
    out = {k: [] for k in ["xp", "level", "cs", "jungleCs", "dmgChamp", "dmgTaken",
                           "kills", "deaths", "assists", "solo", "elite"]}
    s = set(pids)
    K = D = A = S = E = 0
    for frame in timeline["info"]["frames"]:
        pf = frame["participantFrames"]
        out["xp"].append(sum(pf[str(i)]["xp"] for i in pids))
        out["level"].append(sum(pf[str(i)]["level"] for i in pids))
        out["cs"].append(sum(pf[str(i)]["minionsKilled"] for i in pids))
        out["jungleCs"].append(sum(pf[str(i)]["jungleMinionsKilled"] for i in pids))
        out["dmgChamp"].append(sum(pf[str(i)]["damageStats"]["totalDamageDoneToChampions"] for i in pids))
        out["dmgTaken"].append(sum(pf[str(i)]["damageStats"]["totalDamageTaken"] for i in pids))
        for event in frame["events"]:
            if event["type"] == "CHAMPION_KILL":
                assist = event.get("assistingParticipantIds", [])
                if event.get("killerId") in s:
                    K += 1
                    if not assist:          # 어시스트가 없으면 솔로킬
                        S += 1
                if event.get("victimId") in s:
                    D += 1
                if s & set(assist):
                    A += 1
            elif event["type"] == "ELITE_MONSTER_KILL" and event.get("killerId") in s:
                E += 1
        for k, v in zip(["kills", "deaths", "assists", "solo", "elite"], [K, D, A, S, E]):
            out[k].append(v)
    return out

def get_lane_feature(match, timeline, data, lane):
    # 누적 '격차'(gap)로 통일: 블루 - 레드 / 레드 - 블루
    blue = get_side_cum(timeline, get_lane_pids(data, lane, "blue"))
    red  = get_side_cum(timeline, get_lane_pids(data, lane, "red"))
    for k in LANE_FEATS[lane]:
        data[lane]["blue"]["feature"][k + "DiffCum"] = [b - r for b, r in zip(blue[k], red[k])]
        data[lane]["red"]["feature"][k + "DiffCum"]  = [r - b for b, r in zip(blue[k], red[k])]

    # 정답(y): 게임 종료 시점의 라인 골드 격차 (블루 - 레드)
    gold = {p["participantId"]: p["goldEarned"] for p in match["info"]["participants"]}
    b_gold = sum(gold[i] for i in get_lane_pids(data, lane, "blue"))
    r_gold = sum(gold[i] for i in get_lane_pids(data, lane, "red"))
    data[lane]["blue"]["goldGapFinal"] = b_gold - r_gold
    data[lane]["red"]["goldGapFinal"]  = r_gold - b_gold


def main():
    with open("match_0.json", "r", encoding="utf-8") as f:
        match = json.load(f)
    with open("timeline_0.json", "r", encoding="utf-8") as f:
        timeline = json.load(f)
    try:    # 챌린저 파일이 없어도 동작하도록 처리
        with open("puuid_challengers.txt", "r", encoding="utf-8") as f:
            challengers = f.read().splitlines()
    except FileNotFoundError:
        challengers = []

    all_data = []
    for m, tl in zip(match, timeline):
        data = get_default_match_data(m, tl, challengers)
        for lane in ["TOP", "MIDDLE", "JUNGLE", "BOTTOM"]:
            get_lane_feature(m, tl, data, lane)
        all_data.append(data)

    with open("features.json", "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False)
    print(f"{len(all_data)}경기 4개 라인 피처 추출 완료 -> features.json")

if __name__ == "__main__":
    main()