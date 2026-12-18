import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediaopt.acquisition import expected_improvement


@given(x=st.floats(min_value=-10, max_value=10), sd=st.floats(min_value=0.1, max_value=2))
def test_expected_improvement_is_equal_to_sd_times_pdf_when_mean_equals_best(x: float, sd: float) -> None:
    """If the mean prediction equals the best-so-far, the expected improvement is equal to sd * PDF of the
    standard normal distribution at 0."""
    assert expected_improvement(mean=x, sd=sd, best=x) == pytest.approx(sd * 0.3989, rel=1e-3)


def test_expected_improvement_raises_for_negative_sd() -> None:
    """The expected improvement function should raise a ValueError when sd is negative."""
    with pytest.raises(ValueError):
        expected_improvement(mean=0, sd=-1, best=0)


@given(
    x=st.floats(min_value=-10, max_value=10),
    best=st.floats(min_value=-10, max_value=10),
)
def test_expected_improvement_returns_max_gain_or_zero_when_sd_is_zero(x: float, best: float) -> None:
    """When sd is zero, the expected improvement should return max(mean - best, 0)."""
    assert expected_improvement(mean=x, sd=0, best=best) == pytest.approx(max(x - best, 0))


@given(
    x=st.floats(min_value=-10, max_value=10),
    sd=st.floats(min_value=0, max_value=10),
    best=st.floats(min_value=-10, max_value=10),
)
def test_expected_improvement_can_not_be_negative(x: float, sd: float, best: float) -> None:
    """The expected improvement should never be negative."""
    assert expected_improvement(mean=x, sd=sd, best=best) >= 0
