from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from desk_harness.perception.types import GroundingHit


class Grounder(ABC):
    """Open-vocabulary: natural language (+ optional VLM pixel hint) → image region."""

    name: str

    @abstractmethod
    def ground(
        self,
        image: np.ndarray,
        query: str,
        *,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> list[GroundingHit]:
        ...
