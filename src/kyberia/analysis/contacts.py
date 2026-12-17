"""Contacts joueur-ballon.

Méthode actuelle (baseline héritée) : un contact = un changement brusque de direction
du ballon (`traj_change`). Plusieurs frames consécutives au-dessus du seuil sont un seul
contact, daté au pic d'angle. Faux positifs connus : rebonds au sol, filet, antenne.

Pour essayer une autre méthode (modèle d'événements, fusion avec les gestes…), créer une
nouvelle classe enregistrée sous un autre nom qui produit le même tableau `contacts`, et
la choisir dans la config d'analyse : les étapes suivantes n'ont pas à changer.
"""

import numpy as np
import pandas as pd

from kyberia.analysis.base import AnalysisStep, runs
from kyberia.analysis.match import MatchData
from kyberia.core.registry import ANALYZERS

CONTACT_COLUMNS = ["contact_id", "rally_id", "frame", "time_s", "x", "y", "angle", "method"]


@ANALYZERS.register("contacts_from_trajectory")
class ContactsFromTrajectory(AnalysisStep):
    requires = ("ball",)
    produces = ("contacts",)

    def __init__(self, merge_gap_frames: int = 3, min_gap_s: float = 0.25) -> None:
        self.merge_gap, self.min_gap_s = merge_gap_frames, min_gap_s

    def run(self, match: MatchData) -> None:
        ball = match.ball
        changes = ball["traj_change"].to_numpy(dtype=bool)
        # Combler les petits trous : un contact bruité ne doit pas compter deux fois.
        if self.merge_gap > 0:
            for start, end in runs(~changes):
                if start > 0 and end < len(changes) and end - start <= self.merge_gap:
                    changes[start:end] = True

        angle = ball["angle"].to_numpy()
        peaks = [start + int(np.argmax(angle[start:end])) for start, end in runs(changes)]

        # Deux touches ne peuvent pas être plus proches que `min_gap_s` : on garde le premier.
        min_gap = self.min_gap_s * match.video.fps
        kept: list[int] = []
        for f in peaks:
            if not kept or f - kept[-1] >= min_gap:
                kept.append(f)

        rows = ball.iloc[kept]
        match.tables["contacts"] = pd.DataFrame(
            {
                "contact_id": np.arange(len(rows)),
                "rally_id": rows["rally_id"].to_numpy(),
                "frame": rows["frame"].to_numpy(),
                "time_s": rows["time_s"].to_numpy(),
                "x": rows["x"].to_numpy(),
                "y": rows["y"].to_numpy(),
                "angle": rows["angle"].to_numpy(),
                "method": "trajectory",
            },
            columns=CONTACT_COLUMNS,
        )
