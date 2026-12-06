"""Registre de composants.

Chaque modèle / source / étape s'enregistre sous un nom avec un décorateur.
Les configs YAML référencent ensuite ces noms : ajouter un composant ne demande
jamais de modifier le code existant, seulement d'ajouter un fichier.

    @STEPS.register("resize")
    class Resize(FrameStep): ...
"""

from collections.abc import Callable
from typing import Any


class Registry[T]:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str | None = None) -> Callable[[type[T]], type[T]]:
        def decorator(obj: type[T]) -> type[T]:
            key = name or obj.__name__
            if key in self._items:
                raise KeyError(
                    f"{self.kind} '{key}' déjà enregistré par {self._items[key].__module__}"
                )
            self._items[key] = obj
            return obj

        return decorator

    def get(self, name: str) -> type[T]:
        if name not in self._items:
            available = ", ".join(sorted(self._items)) or "(aucun)"
            raise KeyError(f"{self.kind} inconnu : '{name}'. Disponibles : {available}")
        return self._items[name]

    def build(self, name: str, **params: Any) -> T:
        return self.get(name)(**params)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items


# Registres globaux du projet.
MODELS: Registry = Registry("model")
SOURCES: Registry = Registry("source")
STEPS: Registry = Registry("step")
ANALYZERS: Registry = Registry("analyzer")  # étapes d'analyse de match (sur tableaux)
