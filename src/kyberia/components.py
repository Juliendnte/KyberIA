"""Importe tous les packages de composants pour remplir les registres.

Pour ajouter un nouveau package de composants, l'importer ici.
Les dépendances lourdes (torch, ultralytics) sont importées paresseusement
à l'intérieur des composants, donc cet import reste léger.
"""


def load_components() -> None:
    import kyberia.analysis  # noqa: F401
    import kyberia.inference  # noqa: F401
    import kyberia.models  # noqa: F401
    import kyberia.preprocessing  # noqa: F401
