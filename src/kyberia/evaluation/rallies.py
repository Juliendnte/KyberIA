"""Évaluation du découpage JEU / NON_JEU contre les échanges DataVolley.

Référence : un échange DataVolley va du service à la dernière touche, à la seconde près
(`video_s`). Le point est saisi ~4 s après la dernière touche (constaté sur FRA-GER) : ce
n'est pas la fin du jeu, on ne s'en sert pas. Les points sans aucune touche (pénalités)
sont écartés.

Deux niveaux :
- par frame : précision / rappel du JEU, hors d'une marge autour de chaque frontière de
  référence (DataVolley est à la seconde, nous à la frame) ;
- par échange : un échange réel est « trouvé » si un échange détecté en couvre au moins
  `min_cover` ; un échange détecté qui couvre plusieurs échanges réels les a « fusionnés ».
"""

import numpy as np
import pandas as pd

from kyberia.evaluation.metrics import Scores

RALLY_COLUMNS = ["set", "rally", "start_s", "end_s"]


def reference_rallies(actions: pd.DataFrame, end_margin_s: float) -> pd.DataFrame:
    """actions.csv de `kyberia datavolley` -> un échange par ligne (start_s, end_s).

    `end_margin_s` : temps entre la dernière touche et le ballon mort (au sol, hors jeu).
    """
    touches = actions.dropna(subset=["video_s"])
    rallies = touches.groupby(["set", "rally"], as_index=False).agg(
        start_s=("video_s", "min"), end_s=("video_s", "max")
    )
    rallies["end_s"] = rallies["end_s"] + end_margin_s
    return rallies[RALLY_COLUMNS]


def to_mask(intervals: pd.DataFrame, n_frames: int, fps: float) -> np.ndarray:
    """Intervalles en secondes (start_s, end_s inclus) -> masque JEU par frame."""
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in intervals[["start_s", "end_s"]].itertuples(index=False):
        mask[max(0, round(start * fps)) : min(n_frames, round(end * fps) + 1)] = True
    return mask


def rally_scores(
    pred: pd.DataFrame,
    ref: pd.DataFrame,
    n_frames: int,
    fps: float,
    boundary_s: float = 1.0,
    min_cover: float = 0.5,
) -> dict:
    """`pred` : rallies.csv de l'analyse (start_s, end_s). `ref` : `reference_rallies`."""
    pred_mask, ref_mask = to_mask(pred, n_frames, fps), to_mask(ref, n_frames, fps)
    # Marge autour des frontières de référence : ni comptée juste, ni comptée fausse.
    edges = np.flatnonzero(np.diff(ref_mask.astype(np.int8))) + 1
    scored = np.ones(n_frames, dtype=bool)
    margin = round(boundary_s * fps)
    for e in edges:
        scored[max(0, e - margin) : e + margin] = False
    p, r = pred_mask[scored], ref_mask[scored]
    frames = Scores(int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum()))

    found, covering = 0, []
    for start, end in ref[["start_s", "end_s"]].itertuples(index=False):
        overlap = np.minimum(pred["end_s"], end) - np.maximum(pred["start_s"], start)
        best = int(overlap.idxmax()) if len(pred) else None
        if best is not None and overlap[best] >= min_cover * (end - start):
            found += 1
            covering.append(best)
    per_pred = pd.Series(covering).value_counts()
    touching = [
        ((ref["start_s"] <= e) & (ref["end_s"] >= s)).any()
        for s, e in pred[["start_s", "end_s"]].itertuples(index=False)
    ]
    return {
        "frames": frames.as_dict(),
        "ref_rallies": len(ref),
        "pred_rallies": len(pred),
        "found": found,
        # Échanges réels trouvés mais partagés avec d'autres dans un même échange détecté.
        "merged": int(per_pred[per_pred > 1].sum()),
        # Échanges détectés qui ne touchent aucun échange réel (temps mort pris pour du jeu).
        "spurious": int(len(pred) - sum(touching)),
    }
