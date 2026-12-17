"""Caractéristiques du ballon par frame, entrée du classifieur JEU / NON_JEU.

Le ballon est aussi visible et en mouvement hors jeu (renvoyé au serveur, échauffement) :
une frame seule ne suffit pas. On résume donc la trajectoire sur des fenêtres CENTRÉES de
plusieurs durées (post-match : on peut regarder le futur). Positions en fraction de
l'image et vitesses en fraction par seconde : indépendantes de la résolution et du fps.
"""

import numpy as np
import pandas as pd

DEFAULT_WINDOWS_S = (0.5, 1.0, 2.0, 4.0, 8.0)


def _gap_s(visible: np.ndarray, fps: float, reverse: bool) -> np.ndarray:
    """Secondes depuis la dernière (ou jusqu'à la prochaine) frame où le ballon est vu."""
    v = visible[::-1] if reverse else visible
    idx = np.where(v, np.arange(len(v)), -1)
    last = np.maximum.accumulate(idx)
    gap = np.where(last >= 0, np.arange(len(v)) - last, len(v)).astype(np.float32) / fps
    return gap[::-1] if reverse else gap


def ball_features(
    ball: pd.DataFrame, fps: float, width: int, height: int, windows_s=DEFAULT_WINDOWS_S
) -> pd.DataFrame:
    """`ball` : tableau dense (une ligne par frame) frame, visible, x, y, score."""
    visible = ball["visible"].to_numpy(dtype=bool)
    x = ball["x"].to_numpy(dtype=float) / width
    y = ball["y"].to_numpy(dtype=float) / height
    # Vitesses entre deux frames consécutives où le ballon est vu, sinon NaN.
    vx, vy = np.diff(x, prepend=np.nan) * fps, np.diff(y, prepend=np.nan) * fps
    speed = np.hypot(vx, vy)
    series = {
        "visible": pd.Series(visible.astype(np.float32)),
        "score": ball["score"].astype(np.float32).reset_index(drop=True),
        "speed": pd.Series(speed),
        "vy": pd.Series(vy),
        "x": pd.Series(x),
        "y": pd.Series(y),
    }
    out = {
        "gap_prev_s": _gap_s(visible, fps, reverse=False),
        "gap_next_s": _gap_s(visible, fps, reverse=True),
        "y_now": pd.Series(y).ffill().fillna(-1).to_numpy(),
    }
    for w in windows_s:
        n = max(3, round(w * fps) | 1)  # impair : fenêtre bien centrée
        roll = {k: s.rolling(n, center=True, min_periods=1) for k, s in series.items()}
        out[f"visible_{w}s"] = roll["visible"].mean().to_numpy()
        out[f"score_{w}s"] = roll["score"].mean().to_numpy()
        out[f"speed_mean_{w}s"] = roll["speed"].mean().to_numpy()
        out[f"speed_max_{w}s"] = roll["speed"].max().to_numpy()
        out[f"vy_std_{w}s"] = roll["vy"].std().to_numpy()
        out[f"y_mean_{w}s"] = roll["y"].mean().to_numpy()
        out[f"y_min_{w}s"] = roll["y"].min().to_numpy()
        out[f"x_std_{w}s"] = roll["x"].std().to_numpy()
    # NaN = ballon jamais vu dans la fenêtre : valeur hors domaine, que les arbres isolent.
    return pd.DataFrame(out).astype(np.float32).fillna(-1.0)
