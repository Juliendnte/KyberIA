"""Lecture des fichiers DataVolley (référence d'évaluation FFVB)."""

import pandas as pd

from kyberia.evaluation.datavolley import parse_scout_line, read_dvw, video_name

ROTATION = "9;1;4;17;14;11;12;9;14;21;11;5;"
DVW = f"""[3DATAVOLLEYSCOUT]
FILEFORMAT: 2.0
[3TEAMS]
6588;France;3;Coach A;Coach B;
6589;Germany;2;Coach C;Coach D;
[3PLAYERS-H]
0;2;2;*;*;*;*;*;GRE-JEN-90;Nom;Prénom;Nom P.;L;1;False;;;
0;9;6;1;6;1;3;4;NGA-EAR-91;Nom;Prénom;Nom P.;;2;False;;;
[3PLAYERS-V]
1;14;21;3;4;4;4;5;KAR-MOR-96;Nom;Prénom;Nom P.;;2;False;;;
[3VIDEO]
Camera0=D:\\Dvs_Video\\2024-08-05 JO24 FRA-GER 3-2.mp4
[3SCOUT]
*P11>LUp;;;;;;;;1;4;2;;;;{ROTATION}
*09SQ!~~~16A~~~S1-;;;;;;;17.00.01;1;6;5;1;415;;{ROTATION}
a14AT#X5~42~H2F25~~C;s;r;;;;;17.00.06;1;6;5;1;420;;{ROTATION}
*02DH/~~~~~~C;;;;;;;17.00.07;1;6;5;1;421;;{ROTATION}
ap00:01;;;;;;;17.00.08;1;6;5;1;424;;{ROTATION}
**1set;;;;;;;17.30.00;1;6;5;1;2000;;{ROTATION}
"""


def test_attack_line():
    kind, a = parse_scout_line(f"a14AT#X5~42~H2F25~~C;s;r;;;;;17.00.06;1;6;5;1;420;;{ROTATION}")
    assert kind == "action"
    assert (a["team"], a["player_number"], a["skill"]) == ("away", 14, "attack")
    assert (a["skill_type"], a["evaluation"], a["attack_code"]) == ("T", "#", "X5")
    assert (a["start_zone"], a["end_zone"], a["skill_subtype"], a["num_players"]) == (
        4, 2, "H", "2"
    )  # fmt: skip
    assert (a["point_phase"], a["attack_phase"]) == ("sideout", "reception")
    assert (a["set"], a["video_s"]) == (1, 420)
    assert a["position"] == 3  # 14 est 3e dans la rotation visiteur 12;9;14;21;11;5


def test_read_dvw(tmp_path):
    path = tmp_path / "m.dvw"
    path.write_text(DVW, encoding="latin-1")
    m = read_dvw(path)
    assert (m.home, m.away) == ("France", "Germany")
    assert video_name(m) == "2024-08-05 JO24 FRA-GER 3-2.mp4"
    assert list(m.actions["skill"]) == ["serve", "attack", "dig"]
    serve = m.actions.iloc[0]
    assert (serve["position"], serve["start_zone"], serve["end_zone"]) == (1, 1, 6)
    assert pd.isna(m.actions.iloc[2]["position"])  # libero : hors rotation
    assert m.points.to_dict("records") == [
        {"set": 1, "rally": 1, "video_s": 424, "team": "away", "home_score": 0, "away_score": 1}
    ]
    assert "Nom" not in m.players.to_string()  # jamais de noms
    assert m.players.set_index("number")["role"].to_dict() == {2: "libero", 9: "outside",
                                                                14: "outside"}  # fmt: skip
    assert list(m.with_frames(30)["frame"]) == [12450, 12600, 12630]


def test_ball_direction():
    """Service domicile -> réception visiteur -> passe -> attaque -> défense domicile (fin)."""
    import pandas as pd

    from kyberia.evaluation.datavolley import add_ball_direction

    actions = pd.DataFrame(
        {
            "rally": [1, 1, 1, 1, 1, 2, 3],
            "team": ["home", "away", "away", "away", "home", "away", "home"],
            "skill": ["serve", "reception", "set", "attack", "dig", "serve", "serve"],
            "evaluation": ["!", "+", "#", "-", "-", "#", "="],
        }
    )
    out = add_ball_direction(actions)
    assert list(out["ball_to"])[:4] == ["away", "away", "away", "home"]
    assert list(out["direction_change"])[:4] == [True, False, False, True]
    # Dernière touche sans point : sens inconnu.
    assert pd.isna(out["ball_to"][4]) and pd.isna(out["direction_change"][4])
    # Ace (`#`) : le ballon est passé ; service fauté (`=`) : on ne sait pas.
    assert out["ball_to"][5] == "home" and out["direction_change"][5]
    assert pd.isna(out["ball_to"][6]) and pd.isna(out["direction_change"][6])
