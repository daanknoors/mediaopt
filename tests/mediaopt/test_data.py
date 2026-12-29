from pathlib import Path

import pandas as pd
import pytest

from mediaopt import data


def test_load_recipes_keeps_only_passage2_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Point the module at an empty temp folder instead of data/cosenza2022/raw,
    #    and break the download URL: if the files aren't found, the test fails loudly
    #    instead of silently downloading the real data.
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data, "URL", "http://invalid.test/")

    # 2. Write tiny fake files in the same format as the real ones (tab-separated, no header)
    #    BO_data.txt:    14 component columns + 1 assay code column (0 = Passage-2)
    #    BO_outputs.txt: y, y_var (row i belongs to recipe i)
    assay = [0, 1, 0]  # rows 0 and 2 are Passage-2, row 1 is another assay
    X = pd.DataFrame([[0.1 * (i + 1)] * 14 + [code] for i, code in enumerate(assay)])
    Y = pd.DataFrame({"y": [1.0, 2.0, 3.0], "y_var": [0.01, 0.02, 0.03]})
    X.to_csv(tmp_path / "BO_data.txt", sep="\t", header=False, index=False)
    Y.to_csv(tmp_path / "BO_outputs.txt", sep="\t", header=False, index=False)

    # 3. Call the real function: it finds the files, so it never downloads
    df = data.load_recipes()

    # 4. Only the Passage-2 rows survive, with named columns and their own outcomes
    assert df.shape[0] == 2
    assert list(df.columns) == [*data.COLS, "y", "y_var"]
    assert df["y"].tolist() == [1.0, 3.0]  # the recipe in row 1 was dropped, not row 2
    assert df["T"].tolist() == pytest.approx([0.1, 0.3])  # and the inputs stay with their outcomes
    assert df.index.tolist() == [0, 1]  # index is reset after filtering


def test_load_dataset_matches_contract(tmp_path: Path) -> None:
    """The cosenza2022 loader delivers the standard table: named columns, lab units, filtered rows."""
    # 1. The real config, pointed at a temp folder. An absolute data_dir wins over ROOT
    #    (Path("/repo") / "/tmp/x" == Path("/tmp/x")), so no monkeypatch is needed.
    config = data.load_config(data.CONFIG_DIR / "cosenza2022.yaml")
    config.source.data_dir = tmp_path
    config.source.url = "http://invalid.test/"  # fail loudly instead of downloading
    names = config.names

    # 2. Fake files: every component at 0.5 (half of its max), assay codes 0, 1, 0
    assay = [0, 1, 0]
    X = pd.DataFrame([[0.5] * len(names) + [code] for code in assay])
    Y = pd.DataFrame({"y": [1.0, 2.0, 3.0], "y_var": [0.01, 0.02, 0.03]})
    X.to_csv(tmp_path / "BO_data.txt", sep="\t", header=False, index=False)
    Y.to_csv(tmp_path / "BO_outputs.txt", sep="\t", header=False, index=False)

    df = data.load_dataset(config)

    assert list(df.columns) == [*names, "y", "y_var"]  # components, outcome, noise; no assay column
    assert df["y"].tolist() == [1.0, 3.0]  # filter kept the Passage-2 rows only
    assert df.index.tolist() == [0, 1]
    assert df["FBS"].tolist() == pytest.approx([8.75, 8.75])  # lab units: 0.5 x 17.5 % v/v, not 0.5
