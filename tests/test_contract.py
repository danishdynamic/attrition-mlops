import pandas as pd
import pandera.pandas as pa
import pytest

from attrition_mlops.contract import validate


def load(month):
    return pd.read_parquet(f"data/raw/2026-{month:02d}.parquet")


@pytest.mark.parametrize("month", range(1, 12))
def test_valid_months(month):
    validate(load(month))


def test_broken_month():
    with pytest.raises(pa.errors.SchemaErrors):
        validate(load(12))
