"""Annotations de gestes de l'ancienne équipe -> dataset YOLO (format Ultralytics).

Entrée : CSV `video_file, frame, x1, y1, x2, y2, class_label, class_id` (pixels),
         un par match, + les vidéos sources (que Lionel doit encore nous transmettre).
Sortie : <output>/images/<split>/*.jpg et <output>/labels/<split>/*.txt,
         décrit par configs/datasets/gestures.yaml.

Le découpage train / val / test se fait PAR MATCH : deux frames voisines d'un même match
sont presque identiques, les répartir entre train et test gonflerait les scores.

    uv run python scripts/convert_gesture_annotations.py \\
        --annotations "data/raw/annotations/annotations_gestes_*.csv" \\
        --videos data/raw/videos \\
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
                    lines = []
                    for r in wanted.get_group(index).itertuples():
                        cx, cy = (r.x1 + r.x2) / 2 / w, (r.y1 + r.y2) / 2 / h
                        bw, bh = (r.x2 - r.x1) / w, (r.y2 - r.y1) / h
                        lines.append(f"{r.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
                    written += 1
                target += 1
            index += 1
    finally:
        cap.release()
    if target < len(frames):
        print(f"  ! {len(frames) - target} frames annotées au-delà de la fin de {video_path.name}")
    return written


def check_classes(df: pd.DataFrame) -> None:
    """Les class_id des CSV doivent correspondre aux noms de gestures.yaml."""
    names = yaml.safe_load(DATASET_YAML.read_text())["names"]
    pairs = df[["class_id", "class_label"]].drop_duplicates()
    wrong = [(i, lbl) for i, lbl in pairs.itertuples(index=False) if names.get(i) != lbl]
    if wrong:
        raise SystemExit(f"class_id incohérents avec {DATASET_YAML} : {wrong}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--annotations", required=True, help="glob des CSV d'annotations")
    p.add_argument("--videos", required=True, type=Path, help="dossier des vidéos sources")
    p.add_argument("--output", type=Path, default=Path("data/processed/gestures"))
    p.add_argument("--val", nargs="*", default=[], help="vidéos (video_file) de validation")
    p.add_argument("--test", nargs="*", default=[], help="vidéos (video_file) de test")
    args = p.parse_args()

    files = sorted(glob.glob(args.annotations))
    if not files:
        raise SystemExit(f"Aucun CSV pour {args.annotations}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    check_classes(df)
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
