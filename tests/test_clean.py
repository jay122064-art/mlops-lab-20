"""Tests for src/loanrisk/clean.py.

Run them with:  pytest -v
Two tests are written for you. Write the five marked TODO, one at a time, and run
pytest after each one.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loanrisk.clean import (
    normalise_region,
    drop_invalid_rows,
    fill_missing,
    clean,
)

INCOMING = Path(__file__).parent / "data" / "incoming_batch.csv"


@pytest.fixture
def raw():
    """A tiny hand-made table: every row has one thing to clean."""
    return pd.DataFrame(
        {
            "age": [25, 150, 40, 33],
            "income": [50000.0, 60000.0, -100.0, np.nan],
            "employment_years": [2.0, np.nan, 10.0, 5.0],
            "region": [" NORTH ", "west", "Mars", "East"],
        }
    )


# Example 1: a unit test checks one small function with a known input.
def test_normalise_region_fixes_case_and_spaces(raw):
    out = normalise_region(raw)
    assert out["region"].tolist() == ["North", "West", "Unknown", "East"]


# Example 2: this week's real batch from the branches (personal to your roll number).
def test_clean_handles_incoming_batch():
    out = clean(pd.read_csv(INCOMING))
    assert len(out) > 0
    assert out[["age", "income", "employment_years"]].notna().all().all()


def test_drop_invalid_rows_removes_bad_age_and_income(raw):
    out = drop_invalid_rows(raw)
    assert len(out) == 2
    assert out["age"].between(18, 100).all()
    assert (out["income"].dropna() >= 0).all()


def test_fill_missing_leaves_no_nulls(raw):
    out = fill_missing(raw)
    assert out.isnull().sum().sum() == 0


def test_clean_does_not_modify_input(raw):
    original = raw.copy(deep=True)
    clean(raw)
    assert raw.equals(original)


def test_incoming_batch_rows_are_valid():
    from pathlib import Path
    import pandas as pd

    path = Path("tests/data/incoming_batch.csv")
    raw = pd.read_csv(path)
    out = clean(raw)

    assert len(out) > 0
    assert out["age"].between(18, 100).all()
    assert (out["income"] >= 0).all()


def test_region_is_always_valid():
    from hypothesis import given, strategies as st
    from loanrisk.clean import VALID_REGIONS

    @given(st.text())
    def check_region(region):
        out = normalise_region(pd.DataFrame({"region": [region]}))
        assert out["region"].iloc[0] in VALID_REGIONS | {"Unknown"}

    check_region()
