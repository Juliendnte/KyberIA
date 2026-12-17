"""Vidéo de revue d'une analyse de match : ballon, contacts, JEU / NON_JEU, gestes.

Sur chaque frame :
- en haut à gauche : frame, instant, état JEU / NON_JEU du modèle et sa probabilité ;
- en haut à droite : la référence DataVolley (si --dvw), en rouge quand elle diffère ;
- le ballon (vert en JEU, gris hors jeu), sa trace sur 1 s, les contacts (anneau jaune) ;
- les gestes détectés (si --gestures), une couleur par geste ;
- en bas : frise de ±10 s (probabilité, JEU du modèle, JEU DataVolley, contacts).

    M="../KYBERIA/data/data_raw/match_data/2024-08-05 fra-ger 3-2"
    DVW="$M/&2024-08-05 jo24 fra-ger 3-2.dvw"

    uv run python scripts/render_analysis.py \\
        --video "data/raw/2024-08-05 JO24 FRA-GER 3-2.mp4" \\
        --analysis outputs/ball/FRA-GER/ana_model \\
        --dvw "$DVW" \\
        --gestures outputs/review/FRA-GER/predictions.csv \\
        --start-s 410 --duration-s 600 --output outputs/review/FRA-GER/analyse_10min.mp4
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from kyberia.core.types import Detection, Frame, Prediction
from kyberia.inference.visualize import DrawPredictions
from kyberia.preprocessing.io import WriteVideo

GREEN, GREY, RED, YELLOW, WHITE = (
    (60, 200, 60),
    (150, 150, 150),
    (40, 40, 230),
    (0, 220, 255),
    (255, 255, 255),
)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TIMELINE_S, TIMELINE_H = 10.0, 120


def label(img, text, org, color, scale=1.0, bg=(0, 0, 0)):
    (w, h), base = cv2.getTextSize(text, FONT, scale, 2)
    x, y = org
    cv2.rectangle(img, (x - 6, y - h - 8), (x + w + 6, y + base + 4), bg, -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, 2, cv2.LINE_AA)


def reference_mask(
    dvw: Path, n: int, fps: float, end_margin_s: float
) -> tuple[np.ndarray, np.ndarray]:
    from kyberia.evaluation.datavolley import read_dvw
    from kyberia.evaluation.rallies import reference_rallies

    ref = reference_rallies(read_dvw(dvw).actions, end_margin_s)
    mask, ids = np.zeros(n, bool), np.full(n, "", dtype=object)
    for r in ref.itertuples():
        a, b = max(0, round(r.start_s * fps)), min(n, round(r.end_s * fps) + 1)
        mask[a:b], ids[a:b] = True, f"set {r.set} point {r.rally}"
    return mask, ids


def gesture_predictions(path: Path, first: int, last: int) -> dict[int, Prediction]:
    names = yaml.safe_load(Path("configs/datasets/gestures.yaml").read_text())["names"]
    ids = {v: k for k, v in names.items()}
    g = pd.read_csv(path)
    g = g[(g["kind"] == "box") & g["frame"].between(first, last)]
    out: dict[int, Prediction] = {}
    for r in g.itertuples():
        det = Detection((r.x1, r.y1, r.x2, r.y2), r.score, ids.get(r.label, 0), str(r.label))
        out.setdefault(int(r.frame), Prediction()).detections.append(det)
    return out


def timeline(width: int, f: int, fps: float, proba, play, ref, contacts) -> np.ndarray:
    strip = np.full((TIMELINE_H, width, 3), 30, np.uint8)
    half = round(TIMELINE_S * fps)
    lo, hi = f - half, f + half
    # Une valeur par colonne de pixels (et non par frame) : bandes pleines, sans trous.
    xs = np.arange(width)
    frame_at = lo + (xs * (hi - lo) // width)
    idx = np.clip(frame_at, 0, len(proba) - 1)
    inside = (frame_at >= 0) & (frame_at < len(proba))
    for row, (mask, color, name) in enumerate(
        ((play, GREEN, "modele"), (ref, (230, 160, 40), "DataVolley"))
    ):
        y0 = 10 + row * 22
        on = mask[idx] & inside
        strip[y0 : y0 + 16, xs[on]] = color
        cv2.putText(strip, name, (8, y0 + 13), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
    base, top = TIMELINE_H - 8, 60
    pts = np.stack([xs, (base - proba[idx] * (base - top)).astype(int)], 1)[inside]
    cv2.polylines(strip, [pts.reshape(-1, 1, 2)], False, YELLOW, 2)
    cv2.putText(strip, "probabilite JEU", (8, top + 12), FONT, 0.45, YELLOW, 1, cv2.LINE_AA)
    for c in contacts[(contacts >= lo) & (contacts < hi)]:
        cx = (c - lo) * width // (hi - lo)
        cv2.line(strip, (cx, top), (cx, base), (255, 0, 255), 2)
    cv2.line(strip, (width // 2, 0), (width // 2, TIMELINE_H), WHITE, 2)
    return strip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--analysis", type=Path, required=True, help="sortie de kyberia analyze")
    p.add_argument("--dvw", type=Path, help="DataVolley du match, pour comparer")
    p.add_argument("--gestures", type=Path, help="predictions.csv avec les gestes")
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--duration-s", type=float, default=600.0)
    p.add_argument(
        "--end-margin-s", type=float, default=2.0, help="comme configs/datasets/game_state.yaml"
    )
    p.add_argument("--output", required=True)
    p.add_argument(
        "--ffmpeg-args", nargs="+", default=["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "28"]
    )
    args = p.parse_args()

    ball = pd.read_csv(args.analysis / "ball.csv")
    n = len(ball)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = round(args.start_s * fps)
    last = min(n - 1, first + round(args.duration_s * fps) - 1)
    play = (ball["game_state"] == "JEU").to_numpy()
    proba = ball["game_proba"].to_numpy() if "game_proba" in ball else play.astype(float)
    ref, ref_ids = reference_mask(args.dvw, n, fps, args.end_margin_s) if args.dvw else (None, None)
    contacts = pd.read_csv(args.analysis / "contacts.csv")["frame"].to_numpy()
    gestures = gesture_predictions(args.gestures, first, last) if args.gestures else {}
    draw = DrawPredictions(color_by="class", thickness=3, font_scale=0.7)
    x, y = ball["x"].to_numpy(), ball["y"].to_numpy()
    vis, rally = ball["visible"].to_numpy(bool), ball["rally_id"].to_numpy()

    def frames():
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for f in range(first, last + 1):
            ok, img = cap.read()
            if not ok:
                break
            if f in gestures:
                img = draw.process(Frame(img, f, predictions={"g": gestures[f]})).image
            jeu = play[f]
            # Trace du ballon sur 1 s (positions brutes visibles).
            pts = [(int(x[k]), int(y[k])) for k in range(max(0, f - round(fps)), f + 1) if vis[k]]
            for a, b in zip(pts, pts[1:], strict=False):
                if abs(a[0] - b[0]) + abs(a[1] - b[1]) < 200:
                    cv2.line(img, a, b, GREEN if jeu else GREY, 2)
            if vis[f]:
                cv2.circle(img, (int(x[f]), int(y[f])), 14, GREEN if jeu else GREY, 3)
            near = contacts[np.abs(contacts - f) <= 5]
            for c in near:
                if vis[c]:
                    cv2.circle(img, (int(x[c]), int(y[c])), 30, YELLOW, 4)
                    label(img, "contact", (int(x[c]) + 34, int(y[c])), YELLOW, 0.7)
            s = int(f / fps)
            rid = rally[f]
            state = f"JEU  echange {rid}" if jeu else "NON_JEU"
            label(
                img, f"frame {f}  {s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}", (20, 45), WHITE, 1.0
            )
            label(
                img, f"modele : {state}  (p={proba[f]:.2f})", (20, 95), GREEN if jeu else GREY, 1.0
            )
            if ref is not None:
                txt = f"DataVolley : {'JEU  ' + ref_ids[f] if ref[f] else 'NON_JEU'}"
                (w, _), _ = cv2.getTextSize(txt, FONT, 1.0, 2)
                label(img, txt, (img.shape[1] - w - 26, 45), WHITE if ref[f] == jeu else RED, 1.0)
            if ref is not None:
                strip = timeline(img.shape[1], f, fps, proba, play, ref, contacts)
                img[-TIMELINE_H:] = cv2.addWeighted(img[-TIMELINE_H:], 0.25, strip, 0.75, 0)
            yield Frame(img, f, meta={"fps": fps})

    out = WriteVideo(args.output, fps=fps, ffmpeg_args=args.ffmpeg_args)
    count = sum(1 for _ in out(frames()))
    print(f"{count} frames -> {args.output}")


if __name__ == "__main__":
    main()
