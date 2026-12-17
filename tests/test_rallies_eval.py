"""Évaluation du découpage JEU / NON_JEU contre DataVolley."""

import pandas as pd

from kyberia.evaluation.rallies import rally_scores, reference_rallies


def test_reference_rallies_from_touches():
    actions = pd.DataFrame(
        {"set": [1, 1, 1, 1], "rally": [1, 1, 2, 3], "video_s": [10, 14, 30, None]}
    )
    ref = reference_rallies(actions, end_margin_s=2)
    assert ref[["start_s", "end_s"]].values.tolist() == [[10, 16], [30, 32]]


def test_scores_found_merged_spurious():
    ref = pd.DataFrame({"start_s": [10, 30, 60], "end_s": [16, 36, 66]})
    # Un échange détecté couvre les deux premiers, le 3e est raté, un échange en plein temps mort.
    pred = pd.DataFrame({"start_s": [10, 80], "end_s": [36, 85]})
    s = rally_scores(pred, ref, n_frames=100, fps=1, boundary_s=0)
    assert (s["found"], s["merged"], s["spurious"]) == (2, 2, 1)
    assert s["frames"]["tp"] == 14 and s["frames"]["fn"] == 7
    assert s["frames"]["fp"] == 13 + 6  # temps mort entre les deux échanges + échange fictif


def test_perfect_split():
    ref = pd.DataFrame({"start_s": [10, 30], "end_s": [16, 36]})
    s = rally_scores(ref, ref, n_frames=500, fps=10)
    assert (s["found"], s["merged"], s["spurious"]) == (2, 0, 0)
    assert s["frames"]["precision"] == s["frames"]["recall"] == 1.0
