"""Métriques d'évaluation, comparables d'un modèle à l'autre (veille, baseline, régression).

- `event_f1`      : événements datés (contacts, gestes) avec une tolérance de ±N frames.
- `ball_metrics`  : détection du ballon frame par frame (précision / rappel / F1 avec une
                    tolérance en pixels, erreur médiane de position).
- `gesture_f1`    : F1 par classe de geste sur des événements (frame, classe).
- `trajectory_cosine` : similarité des directions de déplacement prédites / réelles.

Règle : le jeu de test se découpe PAR MATCH, jamais par image (deux images voisines se
ressemblent trop, le score serait gonflé).
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass
class Scores:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self) | {"precision": self.precision, "recall": self.recall, "f1": self.f1}


def event_f1(pred_frames, true_frames, tolerance: int) -> Scores:
    """Appariement optimal 1-pour-1 : un événement réel ne valide qu'une seule prédiction."""
    pred, true = np.asarray(pred_frames, float), np.asarray(true_frames, float)
    if len(pred) == 0 or len(true) == 0:
        return Scores(0, len(pred), len(true))
    cost = np.abs(pred[:, None] - true[None, :])
    rows, cols = linear_sum_assignment(np.where(cost <= tolerance, cost, 1e9))
    tp = int((cost[rows, cols] <= tolerance).sum())
    return Scores(tp, len(pred) - tp, len(true) - tp)


def gesture_f1(pred: pd.DataFrame, true: pd.DataFrame, tolerance: int) -> pd.DataFrame:
    """`pred` / `true` : colonnes frame, label. Une ligne par classe + une ligne `macro`."""
    labels = sorted(set(pred["label"]) | set(true["label"]))
    rows = []
    for label in labels:
        s = event_f1(
            pred.loc[pred["label"] == label, "frame"],
            true.loc[true["label"] == label, "frame"],
            tolerance,
        )
        rows.append({"label": label} | s.as_dict())
    out = pd.DataFrame(rows)
    if len(out):
        macro = {"label": "macro"} | out[["precision", "recall", "f1"]].mean().to_dict()
        out = pd.concat([out, pd.DataFrame([macro])], ignore_index=True)
    return out


def ball_metrics(pred: pd.DataFrame, true: pd.DataFrame, max_dist_px: float) -> dict[str, float]:
    """`pred` / `true` : colonnes frame, visible, x, y (une ligne par frame).

    TP : ballon visible des deux côtés à moins de `max_dist_px` ; une détection trop loin
    compte à la fois comme FP et FN (convention TrackNet).
    """
    df = true.merge(pred, on="frame", suffixes=("_t", "_p"), how="left")
    vt = df["visible_t"].fillna(0).astype(bool)
    vp = df["visible_p"].fillna(0).astype(bool)
    dist = np.hypot(df["x_p"] - df["x_t"], df["y_p"] - df["y_t"])
    close = vt & vp & (dist <= max_dist_px)
    far = vt & vp & ~close
    s = Scores(
        int(close.sum()), int((vp & ~vt).sum() + far.sum()), int((vt & ~vp).sum() + far.sum())
    )
    return s.as_dict() | {
        "median_error_px": float(dist[vt & vp].median()) if (vt & vp).any() else float("nan")
    }


def trajectory_cosine(pred_xy: np.ndarray, true_xy: np.ndarray, step: int = 1) -> float:
    """Moyenne du cosinus entre déplacements prédits et réels (1 = mêmes directions).

    Insensible à un décalage constant, sensible aux erreurs de direction : complète
    l'erreur en pixels. Les frames avec un NaN d'un côté ou de l'autre sont ignorées.
    """
    p, t = np.asarray(pred_xy, float), np.asarray(true_xy, float)
    dp, dt = p[step:] - p[:-step], t[step:] - t[:-step]
    norms = np.linalg.norm(dp, axis=1) * np.linalg.norm(dt, axis=1)
    ok = np.isfinite(norms) & (norms > 0)
    if not ok.any():
        return float("nan")
    return float(((dp[ok] * dt[ok]).sum(axis=1) / norms[ok]).mean())
