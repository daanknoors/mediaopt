"""Load the Cosenza et al. (2022) culture-media data.

The published files have no column names. Inputs are the 14 components scaled to 0-1
(0 = none, 1 = maximum concentration in Table 1 of the paper). Outputs are standardised
(mean 0, sd 1): higher = more cells, but original units are lost.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import yaml

from .config import DatasetConfig

ROOT = Path(__file__).resolve().parents[2]  # repo root: src/mediaopt/data.py -> ../..
CONFIG_DIR = ROOT / "configs"

URL = (
    "https://raw.githubusercontent.com/ZacharyCosenza/GradStuff_Cosenza/"
    "18e1173b8370a3981e4ee945028cb939465d8011/DBO_Data/"
)  # pinned version
DATA_DIR = ROOT / "data" / "cosenza2022" / "raw"

# Column order of the file = Table 1 order: (abbreviation, name, max concentration, unit)
COMPONENTS = [
    ("T", "Transferrin", 0.026, "mg/ml"),
    ("I", "Insulin", 0.035, "mg/ml"),
    ("SS", "Sodium selenite", 1.75e-5, "mg/ml"),
    ("AA", "Ascorbic acid", 8.75e-3, "mg/ml"),
    ("Glu", "Glucose", 15.75, "mg/ml"),
    ("Gluta", "Glutamine", 1.519, "mg/ml"),
    ("Albu", "Albumin", 1.4, "mg/ml"),
    ("FBS", "Fetal bovine serum", 17.5, "% v/v"),
    ("H", "Hydrocortisone", 1.75e-5, "mg/ml"),
    ("D", "Dexamethasone", 7.0e-4, "mg/ml"),
    ("P", "Progesterone", 1.75e-5, "mg/ml"),
    ("Esd", "Estradiol", 8.75e-6, "mg/ml"),
    ("Ethan", "Ethanolamine", 6.65e-3, "mg/ml"),
    ("Glutath", "Glutathione", 3.5e-3, "mg/ml"),
]
COLS = [c[0] for c in COMPONENTS]
MAX_CONC = pd.Series({c[0]: c[2] for c in COMPONENTS})


def _read(url: str, data_dir: Path, name: str) -> pd.DataFrame:
    """Read a headerless tab-separated file from data_dir, downloading it from url the first time."""
    path = data_dir / name
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        pd.read_csv(url + name, sep="\t", header=None).to_csv(path, sep="\t", header=False, index=False)
    return pd.read_csv(path, sep="\t", header=None)


def load_recipes() -> pd.DataFrame:
    """The 25 recipes measured with the expensive, reliable assay (Passage-2 cell count).

    Columns: the 14 scaled components, y (cell count, standardised), y_var (replicate variance).
    """
    X, Y = _read(URL, DATA_DIR, "BO_data.txt"), _read(URL, DATA_DIR, "BO_outputs.txt")
    df = X.iloc[:, :14].set_axis(COLS, axis=1)
    df["y"], df["y_var"] = Y[0], Y[1]
    is_passage2 = X[14] == 0  # last column = assay code; 0 = Passage-2 count
    return df[is_passage2].reset_index(drop=True)


def to_concentration(df: pd.DataFrame) -> pd.DataFrame:
    """Scaled 0-1 values -> lab units (Table 1)."""
    return df[COLS] * MAX_CONC


def load_config(path: Path) -> DatasetConfig:
    """Read a dataset config (YAML) and check it against DatasetConfig."""
    with open(path) as f:
        return DatasetConfig.model_validate(yaml.safe_load(f))


def _load_cosenza2022(config: DatasetConfig) -> pd.DataFrame:
    """Cosenza et al. (2022): headerless input and output files, components published as 0-1."""
    source, names = config.source, config.names

    tables = []
    for role in ["inputs", "outputs"]:
        file = source.files[role]
        columns: list[str] = []
        for col in file.columns:  # "components" stands for all component names, in config order
            columns += names if col == "components" else [col]
        tables.append(_read(source.url, ROOT / source.data_dir, file.name).set_axis(columns, axis=1))
    df = pd.concat(tables, axis=1)

    if source.filter:
        df = df[df[source.filter.column] == source.filter.value]
    output_cols = [*names, config.outcome] + ([config.noise] if config.noise else [])
    df = df[output_cols].reset_index(drop=True)
    max_conc = pd.Series({c.name: c.max for c in config.components})
    df[names] = df[names] * max_conc  # published as fraction of max -> lab units
    return df


LOADERS: dict[str, Callable[[DatasetConfig], pd.DataFrame]] = {
    "cosenza2022": _load_cosenza2022,
}


def load_dataset(config: DatasetConfig) -> pd.DataFrame:
    """Raw files -> recipe table in lab units, using the loader named in the config."""
    return LOADERS[config.loader](config)
