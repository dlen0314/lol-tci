# 이 소스코드는 P_TOP(x, t; theta) 기여도 산출 수식에서
# y = f(x, t; theta) 관점의 지도학습으로 볼 때
# 적절한 답안지(라벨)의 y를 선택하는 과정을 간단하게 실습한다.

# 블루/레드팀의 게임 종료시점에서의 골드 합산 수치로 승패를 얼마나 잘 예츨하는지 확인한다.
# 골드 수치는 다른 변수로 변형할 수 있도록 한다.

import json

def main():
    with open("match_0.json", "r", encoding="utf-8") as f:
        match = json.load(f)

    m = match[0]

    # tbs: total blue score; trs: total red score
    for p in m['info']['participants']:
        print(f"팀 : {'블루' if p['teamId'] == 100 else '레드'}")


if __name__ == "__main__":
    main()