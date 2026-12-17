"""Poids TrackNet Keras de l'ancienne équipe (.h5) -> state_dict PyTorch (.pt).

Le .pt se charge avec le modèle `tracknet_keras` (src/kyberia/models/tracknet/keras_compat.py).
h5py n'est pas une dépendance du projet : il ne sert qu'ici, une fois.

    uv run --with h5py python scripts/convert_tracknet_keras.py \\
        ../KYBERIA/models/TrackNet/tracknet_weights.h5 data/weights/tracknet_keras.pt
"""

import argparse
import re
from pathlib import Path

import torch

from kyberia.models.tracknet.keras_compat import build_network, state_dict_from_keras

BN_KEYS = ("gamma:0", "beta:0", "moving_mean:0", "moving_variance:0")


def read_h5(path: Path) -> tuple[list, list]:
    """Couches triées par numéro Keras (conv2d, conv2d_1, ... : l'ordre de construction).

    Le numéro de départ change d'un fichier à l'autre (conv2d_55... dans le modèle
    « occlusion », construit après d'autres dans la même session) : seul l'ordre compte.
    """
    import h5py

    def order(name: str) -> int:
        m = re.search(r"_(\d+)$", name)
        return int(m.group(1)) if m else 0

    with h5py.File(path, "r") as f:
        root = f.get("model_weights", f)
        layers = {name: root[name][name] for name in root if len(root[name])}
        convs = [
            (layers[n]["kernel:0"][()], layers[n]["bias:0"][()])
            for n in sorted((n for n in layers if n.startswith("conv2d")), key=order)
        ]
        bns = [
            tuple(layers[n][k][()] for k in BN_KEYS)
            for n in sorted((n for n in layers if n.startswith("batch_normalization")), key=order)
        ]
    return convs, bns


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("h5", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()

    state = state_dict_from_keras(*read_h5(args.h5))
    build_network().load_state_dict(state)  # strict : toute clé manquante ou en trop échoue
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    print(f"{args.h5.name} -> {args.output} ({sum(v.numel() for v in state.values())} valeurs)")


if __name__ == "__main__":
    main()
