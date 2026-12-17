from kyberia.analysis.base import AnalysisStep
from kyberia.analysis.court import zone_of
from kyberia.analysis.match import MatchData
from kyberia.core.registry import ANALYZERS
from kyberia.utils.logging import get_logger

log = get_logger(__name__)


@ANALYZERS.register("court_projection")
class CourtProjection(AnalysisStep):
    """Place chaque joueur sur le terrain : ajoute court_x, court_y, side, zone à `players`.

    Sans calibration (aucun repère dans la description du match), les colonnes restent
    vides et les étapes suivantes retombent sur les coordonnées image.
    """

    requires = ("players",)

    def run(self, match: MatchData) -> None:
        players = match.players
        if not match.court:
            log.warning("Pas de calibration du terrain : zones non calculées")
            players["court_x"] = players["court_y"] = float("nan")
            players["side"], players["zone"] = "", 0
            return
        xy = match.court.project(
            players["frame"].to_numpy(), players[["foot_x", "foot_y"]].to_numpy()
        )
        players["court_x"], players["court_y"] = xy[:, 0], xy[:, 1]
        players["side"], players["zone"] = zone_of(xy[:, 0], xy[:, 1])
