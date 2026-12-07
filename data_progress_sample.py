# features.json(data_process_sample.py 결과)을 읽어서 라인별로 모델을 학습/비교한다.
# 입력 x: t분 시점의 누적 격차 피처 (블루 - 레드),  출력 y: 게임 종료 시 라인 골드 격차
import json
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

LANES = ["TOP", "MIDDLE", "JUNGLE", "BOTTOM"]

def make_xy(all_data, lane):
    X, y, groups, win = [], [], [], []
    for gi, d in enumerate(all_data):
        feat = d[lane]["blue"]["feature"]          # 블루 관점의 격차
        names = list(feat.keys())
        n = d["numFrames"]
        for t in range(1, n):                      # 0분은 모두 0이므로 제외
            X.append([t] + [feat[k][t] for k in names])
            y.append(d[lane]["blue"]["goldGapFinal"])
            groups.append(gi)
            win.append(d["blueWin"])
    return np.array(X, float), np.array(y, float), np.array(groups), np.array(win, bool), ["t"] + names

def get_models():
    return {
        "Baseline(평균)": None,
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.6, random_state=42),
        "GradBoost": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=42),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000, random_state=42)),
    }

def main():
    with open("features.json", "r", encoding="utf-8") as f:
        all_data = json.load(f)

    for lane in LANES:
        X, y, g, win, names = make_xy(all_data, lane)
        mu, sd = y.mean(), y.std()
        print(f"\n[{lane}] 샘플 {len(y)}개, 입력 {len(names)}개: {names}")
        print(f"{'모델':<16}{'RMSE':>9}{'MAE':>9}{'R2':>8}{'승패정확도':>10}")
        for name, model in get_models().items():
            pred = np.zeros_like(y)
            # 같은 경기가 학습/검증에 섞이지 않도록 경기 단위로 분할
            for tr, te in GroupKFold(5).split(X, y, g):
                if model is None:
                    pred[te] = y[tr].mean()
                else:
                    m = clone(model).fit(X[tr], (y[tr] - mu) / sd)   # y 표준화
                    pred[te] = m.predict(X[te]) * sd + mu
            rmse = mean_squared_error(y, pred) ** 0.5
            print(f"{name:<16}{rmse:>9.1f}{mean_absolute_error(y, pred):>9.1f}{r2_score(y, pred):>8.3f}{((pred > 0) == win).mean():>10.3f}")

if __name__ == "__main__":
    main()