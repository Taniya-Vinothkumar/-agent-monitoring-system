"""Immutable configuration for M7 experiment execution."""

from dataclasses import dataclass
from typing import Literal


MIN_RETRY_LIMIT = 0
MAX_RETRY_LIMIT = 3


@dataclass(frozen=True)
class ExperimentConfig:
    split: Literal["development", "regression"]
    retry_limit: int

    def __post_init__(self) -> None:
        if not isinstance(self.split, str) or self.split not in (
            "development",
            "regression",
        ):
            raise ValueError("split must be 'development' or 'regression'.")
        if isinstance(self.retry_limit, bool) or not isinstance(
            self.retry_limit, int
        ):
            raise ValueError("retry_limit must be an integer from 0 through 3.")
        if not MIN_RETRY_LIMIT <= self.retry_limit <= MAX_RETRY_LIMIT:
            raise ValueError("retry_limit must be an integer from 0 through 3.")
