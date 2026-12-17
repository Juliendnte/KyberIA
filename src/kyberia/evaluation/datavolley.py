"""Lecture des fichiers DataVolley (`.dvw`) : la référence d'évaluation (FFVB).

Un `.dvw` est le relevé d'un match fait par un statisticien : une ligne par touche de balle,
avec l'instant dans la vidéo (en secondes) et la rotation des deux équipes. On s'en sert
comme vérité terrain pour les actions, les complexes et les stats par poste
(voir docs/etat-du-projet.md). Notre granularité est plus fine (la frame) : on compare à
DataVolley à sa résolution, avec une tolérance d'au moins une seconde.

Ce qu'on lit (section `[3SCOUT]`, champs séparés par `;`) :

    a14AT#X5~42~H2F25~~C;s;r;;;;;17.00.06;1;6;5;1;420;;9;1;4;17;14;11;12;9;14;21;11;5;
    │││ │││ │ ││ │││     │ │      │       │ │ │ │ │      └ rotation : joueurs en P1..P6,
    │││ │││ │ ││ │││     │ │      │       │ │ │ │ │        domicile puis visiteurs
    │││ │││ │ ││ │││     │ │      │       │ │ │ │ └ instant dans la vidéo (s)
    │││ │││ │ ││ │││     │ │      │       │ │ │ └ numéro du fichier vidéo
    │││ │││ │ ││ │││     │ │      │       │ └─┴ poste du passeur domicile / visiteur
    │││ │││ │ ││ │││     │ │      │       └ set
    │││ │││ │ ││ │││     │ │      └ heure
    │││ │││ │ ││ │││     │ └ phase d'attaque : r = après réception, t = transition
    │││ │││ │ ││ │││     └ phase : s = side-out (équipe en réception), p = break-point
    │││ │││ │ ││ ││└ nombre de joueurs (contreurs pour une attaque), puis code spécial
    │││ │││ │ ││ │└ sous-type (attaque : H fort, P placé, T bidouille)
    │││ │││ │ ││ └ sous-zone d'arrivée (A-D)
    │││ │││ │ │└ zone d'arrivée
    │││ │││ │ └ zone de départ
    │││ │││ └ combinaison d'attaque (X5) ou appel du passeur (K7), puis cible de la passe
    │││ ││└ évaluation : # parfait, + positif, ! moyen, - négatif, / mauvais, = faute
    │││ │└ type : H haute, M demi, Q rapide, T tendue, U super, N vite, O autre
    │││ └ geste : S service, R réception, E passe, A attaque, B contre, D défense, F balle facile
    ││└ numéro du joueur ($$ = inconnu)
    │└ (numéro sur deux caractères)
    └ équipe : * domicile, a visiteur

Les autres lignes de `[3SCOUT]` (points `*p01:01`, passeur `*P11`, zone du passeur `*z6`,
changements `*c0910`, temps morts `*T`, fins de set `**1set`) ne sont pas des touches. On
garde seulement les points, utiles pour découper les échanges.

Colonnes calculées : `rally` (numéro d'échange, d'un point au suivant), `ball_to` et
`direction_change` (sens du ballon après la touche, voir `add_ball_direction`).

On ne lit pas les noms des joueurs (`[3PLAYERS-*]`) : le projet ne fait jamais de stats par
joueur. On garde le numéro et le rôle, qui servent à relier une touche à un poste.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ENCODING = "latin-1"  # fichiers générés par Data Volley sous Windows

SKILLS = {
    "S": "serve",
    "R": "reception",
    "E": "set",
    "A": "attack",
    "B": "block",
    "D": "dig",
    "F": "freeball",
}
# Rôle (champ 14 des lignes joueurs) : codes de Data Volley.
ROLES = {"0": "unknown", "1": "libero", "2": "outside", "3": "opposite", "4": "middle",
         "5": "setter"}  # fmt: skip
TEAMS = {"*": "home", "a": "away"}

SKILL_RE = re.compile(r"^([*a])(\d\d|\$\$)([SREABDF])(.*)$")
POINT_RE = re.compile(r"^([*a])p(\d+):(\d+)")

ACTION_COLUMNS = [
    "set",
    "rally",
    "video_s",
    "team",
    "player_number",
    "position",
    "skill",
    "skill_type",
    "evaluation",
    "attack_code",
    "set_target",
    "start_zone",
    "end_zone",
    "end_subzone",
    "skill_subtype",
    "num_players",
    "special_code",
    "point_phase",
    "attack_phase",
    "home_setter_position",
    "away_setter_position",
    "ball_to",
    "direction_change",
    "code",
]
# Entiers qui peuvent manquer (libero hors rotation, zone non relevée) : Int64 garde les
# entiers au lieu de passer en float avec NaN.
INT_NAMES = ["set", "rally", "video_s", "player_number", "position", "start_zone", "end_zone",
             "home_setter_position", "away_setter_position"]  # fmt: skip
INT_COLUMNS = dict.fromkeys(INT_NAMES, "Int64")
POINT_COLUMNS = ["set", "rally", "video_s", "team", "home_score", "away_score"]
PLAYER_COLUMNS = ["team", "number", "role", "libero"]


@dataclass
class DataVolleyMatch:
    video: str | None  # chemin de la vidéo d'origine (`[3VIDEO]`), on n'en garde que le nom
    home: str
    away: str
    actions: pd.DataFrame  # une ligne par touche, colonnes ACTION_COLUMNS
    points: pd.DataFrame  # une ligne par point marqué, colonnes POINT_COLUMNS
    players: pd.DataFrame  # numéro + rôle, sans nom, colonnes PLAYER_COLUMNS

    def with_frames(self, fps: float) -> pd.DataFrame:
        """Actions avec la frame correspondante (précision : la seconde de DataVolley)."""
        out = self.actions.copy()
        out["frame"] = (out["video_s"] * fps).round().astype("Int64")
        return out


def read_sections(path: str | Path) -> dict[str, list[str]]:
    """`[3XXX]` -> lignes non vides de la section."""
    sections: dict[str, list[str]] = {}
    current = None
    for raw in Path(path).read_text(encoding=ENCODING, errors="replace").splitlines():
        line = raw.strip()
        header = re.fullmatch(r"\[(3[A-Z0-9-]+)\]", line)
        if header:
            current = header.group(1)
            sections[current] = []
        elif current and line:
            sections[current].append(line)
    return sections


def _int(value: str) -> int | None:
    value = value.strip()
    return int(value) if value.lstrip("-").isdigit() else None


def _char(value: str) -> str | None:
    """Champ d'un caractère du code ; `~` ou absent = non renseigné."""
    return None if value in ("", "~") else value


def parse_scout_line(line: str) -> tuple[str, dict] | None:
    """Une ligne de `[3SCOUT]` -> ("action" | "point", champs), ou None si ce n'est ni l'un
    ni l'autre."""
    fields = line.split(";")
    fields += [""] * (26 - len(fields))
    code = fields[0]
    context = {"set": _int(fields[8]), "video_s": _int(fields[12])}

    point = POINT_RE.match(code)
    if point:
        team, home, away = point.groups()
        return "point", context | {
            "team": TEAMS[team], "home_score": int(home), "away_score": int(away)
        }  # fmt: skip

    skill = SKILL_RE.match(code)
    if not skill:
        return None
    team, number, letter, rest = skill.groups()
    c = rest.ljust(12, "~")  # positions fixes, `~` = vide
    rotation = [_int(v) for v in fields[14:26]]
    home_rot, away_rot = rotation[:6], rotation[6:]
    player = None if number == "$$" else int(number)
    lineup = home_rot if team == "*" else away_rot
    return "action", context | {
        "team": TEAMS[team],
        "player_number": player,
        # Poste de rotation (1-6) du joueur au début de l'échange ; None pour le libero, qui
        # n'apparaît pas dans la rotation. Ce n'est PAS l'endroit où il se trouve après les
        # permutations qui suivent le service.
        "position": lineup.index(player) + 1 if player in lineup else None,
        "skill": SKILLS[letter],
        "skill_type": _char(c[0]),
        "evaluation": _char(c[1]),
        "attack_code": None if c[2:4] == "~~" else c[2:4],
        "set_target": _char(c[4]),
        "start_zone": _int(c[5]) if c[5] != "~" else None,
        "end_zone": _int(c[6]) if c[6] != "~" else None,
        "end_subzone": _char(c[7]),
        "skill_subtype": _char(c[8]),
        "num_players": _char(c[9]),
        "special_code": _char(c[10]),
        "point_phase": {"s": "sideout", "p": "breakpoint"}.get(fields[1]),
        "attack_phase": {"r": "reception", "t": "transition"}.get(fields[2]),
        "home_setter_position": _int(fields[9]),
        "away_setter_position": _int(fields[10]),
        "code": code,
    }


def _players(lines: list[str], team: str) -> list[dict]:
    rows = []
    for line in lines:
        f = line.split(";")
        if len(f) > 13 and _int(f[1]) is not None:
            rows.append({"team": team, "number": int(f[1]), "role": ROLES.get(f[13], "unknown"),
                         "libero": f[12] == "L"})  # fmt: skip
    return rows


# Dernière touche d'un échange réussie (`#`) : le ballon est parti chez l'adversaire (ace,
# attaque gagnante, contre gagnant, balle facile tombée). Pour une faute ou une autre
# évaluation, on ne sait pas où il est allé.
WINNING_LAST_TOUCH = {"serve", "attack", "block", "freeball"}


def add_ball_direction(actions: pd.DataFrame) -> pd.DataFrame:
    """Ajoute le sens du ballon après chaque touche.

    - `ball_to` : équipe (`home` / `away`) vers laquelle part le ballon, c'est-à-dire celle qui
      fait la touche suivante du même échange.
    - `direction_change` : True si la touche a envoyé le ballon de l'autre côté du filet
      (service reçu, attaque défendue, contre renvoyé chez l'attaquant…), False si l'équipe
      garde le ballon (réception puis passe…).

    DataVolley ne relève que les touches : le sens se déduit de la touche suivante. Pour la
    dernière touche d'un échange, il n'y en a pas ; on ne conclut que si elle a fait le
    point (`#`, voir WINNING_LAST_TOUCH), sinon les deux colonnes restent vides.
    """
    out = actions.copy()
    other = {"home": "away", "away": "home"}
    next_team = out.groupby("rally", sort=False)["team"].shift(-1)
    is_last = next_team.isna()
    winning = is_last & (out["evaluation"] == "#") & out["skill"].isin(WINNING_LAST_TOUCH)
    ball_to = next_team.where(~is_last, out["team"].map(other).where(winning))
    out["ball_to"] = ball_to
    out["direction_change"] = (ball_to != out["team"]).astype("boolean").mask(ball_to.isna())
    return out


def read_dvw(path: str | Path) -> DataVolleyMatch:
    """Lit un `.dvw` : actions, points, joueurs (sans nom) et vidéo d'origine."""
    sections = read_sections(path)
    actions, points = [], []
    rally = 1  # un échange se termine par une ligne de point
    for line in sections.get("3SCOUT", []):
        parsed = parse_scout_line(line)
        if parsed:
            kind, row = parsed
            row["rally"] = rally
            if kind == "action":
                actions.append(row)
            else:
                points.append(row)
                rally += 1

    teams = [line.split(";") for line in sections.get("3TEAMS", [])]
    video = next(
        (line.split("=", 1)[1] for line in sections.get("3VIDEO", []) if "=" in line), None
    )
    players = _players(sections.get("3PLAYERS-H", []), "home") + _players(
        sections.get("3PLAYERS-V", []), "away"
    )
    return DataVolleyMatch(
        video=video,
        home=teams[0][1] if teams else "",
        away=teams[1][1] if len(teams) > 1 else "",
        actions=add_ball_direction(pd.DataFrame(actions, columns=ACTION_COLUMNS)).astype(
            INT_COLUMNS
        ),
        points=pd.DataFrame(points, columns=POINT_COLUMNS).astype(
            {"set": "Int64", "rally": "Int64", "video_s": "Int64"}
        ),
        players=pd.DataFrame(players, columns=PLAYER_COLUMNS),
    )


def video_name(match: DataVolleyMatch) -> str | None:
    """Nom du fichier vidéo référencé (`D:\\Dvs_Video\\x.mp4` -> `x.mp4`)."""
    return match.video.replace("\\", "/").rsplit("/", 1)[-1] if match.video else None
