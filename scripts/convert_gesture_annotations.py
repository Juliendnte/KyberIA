"""Annotations de gestes de l'ancienne équipe -> dataset YOLO (format Ultralytics).

Entrée : CSV `video_file, frame, x1, y1, x2, y2, class_label, class_id` (pixels),
         un par match, + les vidéos sources (data/raw/, reçues le 2026-12-16).
Les labels de `ignored_labels` (gestures.yaml) sont écartés, les boîtes recadrées dans l'image.
Sortie : <output>/images/<split>/*.jpg et <output>/labels/<split>/*.txt,
         décrit par configs/datasets/gestures.yaml.

Le découpage train / val / test se fait PAR MATCH : deux frames voisines d'un même match
sont presque identiques, les répartir entre train et test gonflerait les scores.

    uv run python scripts/convert_gesture_annotations.py \\
        --annotations "data/interim/annotations_gestes_*.csv" \\
            "data/interim/2025-10-05_Aixplosif_T-rAix.csv" \\
            "data/interim/AGDE_MARIGNANE_set02_GOPRO-26oct24_30fps.csv" \\
            "data/interim/Match VS ASPTT.csv" \\
        --videos data/raw \\
        --val "2024-08-05 JO24 FRA-GER 3-2.mp4" --test "2024-08-07 JO24 ITA-FRA 0-3.mp4"
"""

import argparse
import glob
from pathlib import Path

import cv2
import pandas as pd
import yaml

DATASET_YAML = Path("configs/datasets/gestures.yaml")


def split_of(video: str, val: set[str], test: set[str]) -> str:
    return "test" if video in test else "val" if video in val else "train"


def yolo_lines(rows: pd.DataFrame, width: int, height: int) -> list[str]:
    """Boîtes en pixels -> lignes YOLO `classe cx cy w h` (fractions de l'image).

    Les boîtes qui débordent de l'image (joueur coupé par le bord, ~120 sur 44 000 dans les
    annotations reçues) sont recadrées : YOLO rejette les coordonnées hors de [0, 1]. Une
    boîte vide après recadrage est écartée.
    """
    lines = []
    for r in rows.itertuples():
        x1, x2 = max(0.0, float(r.x1)), min(float(width), float(r.x2))
        y1, y2 = max(0.0, float(r.y1)), min(float(height), float(r.y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{r.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def convert_video(video_path: Path, rows: pd.DataFrame, out: Path, split: str) -> int:
    """Lit la vidéo une seule fois, dans l'ordre, et écrit les frames annotées."""
    wanted = rows.groupby("frame")
    frames = sorted(wanted.groups)
    cap = cv2.VideoCapture(str(video_path))
    stem = video_path.stem.replace(" ", "_")
    written, index, target = 0, 0, 0
    try:
        while target < len(frames):
            ok = cap.grab()
            if not ok:
                break
            if index == frames[target]:
                ok, image = cap.retrieve()
                if ok:
                    h, w = image.shape[:2]
                    name = f"{stem}_{index:07d}"
                    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), image)
                    lines = yolo_lines(wanted.get_group(index), w, h)
                    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
                    written += 1
                target += 1
            index += 1
    finally:
        cap.release()
    if target < len(frames):
        print(f"  ! {len(frames) - target} frames annotées au-delà de la fin de {video_path.name}")
    return written


def drop_ignored(df: pd.DataFrame, dataset: dict) -> pd.DataFrame:
    """Retire les labels listés dans `ignored_labels` de gestures.yaml (ex. freeball)."""
    ignored = set(dataset.get("ignored_labels", []))
    dropped = df["class_label"].isin(ignored)
    if dropped.any():
        counts = df.loc[dropped, "class_label"].value_counts().to_dict()
        print(f"Labels écartés (ignored_labels) : {counts}")
    return df[~dropped]


def check_classes(df: pd.DataFrame, dataset: dict) -> None:
    """Les class_id des CSV doivent correspondre aux noms de gestures.yaml."""
    names = dataset["names"]
    pairs = df[["class_id", "class_label"]].drop_duplicates()
    wrong = [(i, lbl) for i, lbl in pairs.itertuples(index=False) if names.get(i) != lbl]
    if wrong:
        raise SystemExit(f"class_id incohérents avec {DATASET_YAML} : {wrong}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--annotations", required=True, nargs="+", help="CSV ou globs d'annotations")
    p.add_argument("--videos", required=True, type=Path, help="dossier des vidéos sources")
    p.add_argument("--output", type=Path, default=Path("data/processed/gestures"))
    p.add_argument("--val", nargs="*", default=[], help="vidéos (video_file) de validation")
    p.add_argument("--test", nargs="*", default=[], help="vidéos (video_file) de test")
    args = p.parse_args()

    files = sorted({f for pattern in args.annotations for f in glob.glob(pattern)})
    if not files:
        raise SystemExit(f"Aucun CSV pour {args.annotations}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    dataset = yaml.safe_load(DATASET_YAML.read_text())
    df = drop_ignored(df, dataset)
    check_classes(df, dataset)
    for split in ("train", "val", "test"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    val, test = set(args.val), set(args.test)
    for video, rows in df.groupby("video_file"):
        path = args.videos / video
        if not path.is_file():
            print(f"[IGNORÉ] vidéo absente : {path}")
            continue
        split = split_of(video, val, test)
        n = convert_video(path, rows, args.output, split)
        print(f"{video} -> {split} : {n} images, {len(rows)} boîtes")


if __name__ == "__main__":
    main()
