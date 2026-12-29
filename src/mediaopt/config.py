"""The shape of a dataset config (configs/*.yaml), checked when it is loaded."""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, PositiveFloat, model_validator


class _Strict(BaseModel):
    """Base for all config blocks: an unknown key (e.g. a typo) is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class Component(_Strict):
    name: str
    full_name: str
    min: float = 0.0
    max: PositiveFloat
    unit: str
    cost_coef: float

    @model_validator(mode="after")
    def _max_above_min(self) -> Self:
        if self.max <= self.min:
            raise ValueError(f"{self.name}: max ({self.max}) must be above min ({self.min})")
        return self


class Filter(_Strict):
    column: str
    value: int | float | str


class DataFile(_Strict):
    name: str
    columns: list[str]  # "components" stands for all component names, in config order


class Source(_Strict):
    data_dir: Path  # relative to the repo root, or absolute
    url: str
    files: dict[str, DataFile]  # role ("inputs", "outputs") -> file
    filter: Filter | None = None  # keep only rows where column == value


class DatasetConfig(_Strict):
    name: str
    loader: str
    source: Source
    outcome: str
    noise: str | None = None  # replicate variance column, if measured
    base_cost: float = 0.0
    baseline: dict[str, float] = {}  # component -> amount in lab units; others are 0
    components: list[Component]

    @property
    def names(self) -> list[str]:
        """Component names, in config order."""
        return [c.name for c in self.components]

    @model_validator(mode="after")
    def _baseline_uses_known_components(self) -> Self:
        unknown = set(self.baseline) - set(self.names)
        if unknown:
            raise ValueError(f"baseline has unknown components: {sorted(unknown)}")
        return self
