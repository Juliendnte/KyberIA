"""Entraîne le classifieur JEU / NON_JEU sur les échanges DataVolley.

    uv run python scripts/train_game_state.py                      # train -> val
    uv run python scripts/train_game_state.py --ball ball_occlusion
    uv run python scripts/train_game_state.py --split test         # UNE fois, à la fin

Sortie : data/weights/game_state_<ball>.joblib (+ .json des scores), à utiliser avec
l'étape `game_state_model` (configs/analysis/). Le seuil se choisit sur la validation.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier

from kyberia.analysis.game_state import GameStateModel
from kyberia.analysis.match import load_match
from kyberia.analysis.rally_features import DEFAULT_WINDOWS_S, ball_features
from kyberia.core.config import AnalysisInputs
from kyberia.evaluation.datavolley import read_dvw
from kyberia.evaluation.rallies import rally_scores, reference_rallies, to_mask

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def load(name: str, dvw: str, cfg: dict, ball: str) -> dict:
    match = load_match(
        Path(cfg["predictions_root"]) / name / "predictions.csv", AnalysisInputs(ball=ball)
    )
    v = match.video
    ref = reference_rallies(read_dvw(Path(cfg["dvw_root"]) / dvw).actions, cfg["end_margin_s"])
    label = to_mask(ref, v.n_frames, v.fps)
    certain = np.ones(v.n_frames, dtype=bool)
    margin = round(cfg["boundary_s"] * v.fps)
    for e in np.flatnonzero(np.diff(label.astype(np.int8))) + 1:
        certain[max(0, e - margin) : e + margin] = False
    feats = ball_features(match.ball, v.fps, v.width, v.height, DEFAULT_WINDOWS_S)
    return {"name": name, "match": match, "ref": ref, "X": feats, "y": label, "certain": certain}


def evaluate(m: dict, proba: np.ndarray, threshold: float, cfg: dict) -> dict:
    step = GameStateModel(model="", threshold=threshold)
    step.apply(m["match"], proba)
    v = m["match"].video
    return rally_scores(m["match"].table("rallies"), m["ref"], v.n_frames, v.fps, cfg["boundary_s"])


def smooth(model, m: dict) -> np.ndarray:
    proba = model.predict_proba(m["X"])[:, 1]
    n = max(1, round(GameStateModel(model="").smooth_s * m["match"].video.fps))
    return pd.Series(proba).rolling(n, center=True, min_periods=1).mean().to_numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=Path("configs/datasets/game_state.yaml"))
    p.add_argument("--ball", default="ball", help="clé du ballon dans predictions.csv")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--stride", type=int, default=3, help="1 frame sur N pour l'entraînement")
    p.add_argument("--output", type=Path, default=Path("data/weights"))
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    train = [load(n, d, cfg, args.ball) for n, d in cfg["matches"]["train"].items()]
    X = pd.concat([m["X"][m["certain"]].iloc[:: args.stride] for m in train])
    y = np.concatenate([m["y"][m["certain"]][:: args.stride] for m in train])
    print(f"entraînement : {len(X)} frames, {y.mean():.1%} JEU, {X.shape[1]} caractéristiques")
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    model.fit(X, y)

    results = {}
    for name, dvw in cfg["matches"][args.split].items():
        m = load(name, dvw, cfg, args.ball)
        proba = smooth(model, m)
        results[name] = {}
        for t in THRESHOLDS:
            s = evaluate(m, proba, t, cfg)
            results[name][t] = s
            f = s["frames"]
            print(
                f"{name} seuil {t} : précision {f['precision']:.2f} rappel {f['recall']:.2f} "
                f"F1 {f['f1']:.2f} | échanges trouvés {s['found']}/{s['ref_rallies']}, "
                f"fusionnés {s['merged']}, fictifs {s['spurious']} (détectés {s['pred_rallies']})"
            )

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f"game_state_{args.ball}.joblib"
    joblib.dump(
        {"model": model, "features": list(X.columns), "windows_s": DEFAULT_WINDOWS_S,
         "ball": args.ball, "trained_on": list(cfg["matches"]["train"])},
        out,
    )  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps({args.split: results}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
