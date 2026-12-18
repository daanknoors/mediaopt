import pandas as pd
import pytest

from mediaopt.cost import BASE_COST, baseline_cost, media_cost
from mediaopt.data import COLS


def test_media_cost_of_empty_recipe_is_base_cost() -> None:
    """Cost of a recipe with all components at zero should equal the base cost."""

    df = pd.DataFrame([{col: 0.0 for col in COLS}])
    cost = media_cost(df)
    assert cost.iloc[0] == pytest.approx(BASE_COST)


def test_baseline_cost_matches_paper_tables() -> None:
    """DMEM + 10 % FBS, worked out by hand from Table 1 of Cosenza et al. (2022).

    FBS 10/17.5 x 14.0 = 8.000, glucose 4.5/15.75 x 0.2 = 0.057,
    glutamine 0.43/1.519 x 0.0209 = 0.006, DMEM base 0.021 -> 8.084
    """
    assert baseline_cost() == pytest.approx(8.084, abs=1e-3)
