"""Check consistency of final 20-minute outputs without retraining."""
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error

from tci_train import make_report, predict_model


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    out = Path(__file__).resolve().parent / "tci_results"
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    old = json.loads((out / "archive_15m" / "summary.json").read_text(encoding="utf-8"))
    assert summary["minute"] == 20 and old["minute"] == 15
    assert summary["pairs_read"] == summary["pairs_total"] == 1076
    assert summary["splits"] == old["splits"]
    assert all(abs(t * 60 - 1200) <= 1 for t in summary["snapshot_minutes"])
    scores = read_csv(out / "tci_match_test.csv")
    assert len(scores) == summary["splits"]["test"]["matches"] * 8
    for blue, red in zip(scores[::2], scores[1::2]):
        assert (blue["matchId"], blue["lane"]) == (red["matchId"], red["lane"])
        assert abs(float(blue["predicted_gap"]) + float(red["predicted_gap"])) < 1e-8
        assert abs(float(blue["tci_percentile"]) + float(red["tci_percentile"]) - 100) < 1e-8
    wanted = {r["matchId"] for r in scores}
    records = {}
    for path in sorted((out / "cache_20m").glob("*.json")):
        with path.open(encoding="utf-8") as f:
            next(f)
            for line in f:
                row = json.loads(line)
                if row["id"] in wanted:
                    records[row["id"]] = row
    assert set(records) == wanted
    for lane, selected in summary["selected"].items():
        model = joblib.load(out / "models" / f"{lane}.joblib")
        assert model["minute"] == 20 and model["target"] == selected["target"] == "gold"
        lane_scores = [r for r in scores if r["lane"] == lane and r["side"] == "blue"]
        x = np.array([[records[r["matchId"]]["lanes"][lane]["x"][k]
                       for k in model["features"]] for r in lane_scores])
        predicted = predict_model(model["model"], x)
        assert np.allclose(predicted, [float(r["predicted_gap"]) for r in lane_scores])
        y = [records[r["matchId"]]["lanes"][lane]["y"]["gold"] for r in lane_scores]
        assert np.isclose(mean_absolute_error(y, predicted), selected["test"]["mae"])
    targets = read_csv(out / "target_validation.csv")
    for row in targets:
        row["validation_accuracy"] = float(row["validation_accuracy"])
    metrics = read_csv(out / "model_metrics.csv")
    for row in metrics:
        for k in ("mae", "rmse", "r2"):
            row[k] = float(row[k])
    players = read_csv(out / "tci_player_test.csv")
    for row in players:
        row["enough_games"] = int(row["enough_games"])
    make_report(out, summary, targets, metrics, players)
    report = (out / "TCI_REPORT.md").read_text(encoding="utf-8")
    assert "python tci_train.py --minute 20 --target gold" in report
    assert "archive_15m/" in report
    assert "탐색적 후속 결과" in report
    digest = hashlib.sha256((out / "archive_15m" / "summary.json").read_bytes()).hexdigest()
    print(json.dumps({"verified_models": 4, "verified_side_scores": len(scores),
                      "archived_15m_summary_sha256": digest, "report_updated": True}))


if __name__ == "__main__":
    main()
