# 라인별로 타겟 후보(골드 / 데미지 / 골드+데미지)가 승패를 얼마나 잘 예측하는지 비교한다.
import json
import numpy as np

LANES = ["TOP", "MIDDLE", "JUNGLE", "BOTTOM"]
POS2LANE = {"TOP": "TOP", "MIDDLE": "MIDDLE", "JUNGLE": "JUNGLE", "BOTTOM": "BOTTOM", "UTILITY": "BOTTOM"}

def lane_gap(m, lane, key):
    # 라인의 블루 - 레드 격차 (BOTTOM은 ADC+SPT 합산)
    s = 0
    for p in m["info"]["participants"]:
        if POS2LANE.get(p["teamPosition"]) == lane:
            s += p[key] if p["teamId"] == 100 else -p[key]
    return s

def main():
    with open("match_0.json", "r", encoding="utf-8") as f:
        match = json.load(f)

    bluewin = []
    for m in match:
        p = m["info"]["participants"][0]
        bluewin.append(p["win"] if p["teamId"] == 100 else not p["win"])
    bluewin = np.array(bluewin)

    print(f"{'라인':<8}{'골드':>8}{'데미지':>8}{'골드+데미지':>12}")
    for lane in LANES:
        gold = np.array([lane_gap(m, lane, "goldEarned") for m in match], float)
        dmg  = np.array([lane_gap(m, lane, "totalDamageDealtToChampions") for m in match], float)
        z = lambda a: (a - a.mean()) / a.std()      # 두 변수를 합칠 때는 정규화
        combo = z(gold) + z(dmg)
        acc = lambda a: ((a > 0) == bluewin).mean()
        print(f"{lane:<8}{acc(gold):>8.3f}{acc(dmg):>8.3f}{acc(combo):>12.3f}")

if __name__ == "__main__":
    main()