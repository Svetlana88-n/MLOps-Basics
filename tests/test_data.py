import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlops_basics.data import generate_pressure_data


@pytest.mark.property
@settings(max_examples=25)
@given(n=st.integers(min_value=1, max_value=200))
def test_generate_shape(n):
    # типа для любого n от 1 до 200: строк n, колонок 5
    data = generate_pressure_data(n, seed=42)
    assert isinstance(data, pd.DataFrame)
    assert data.shape == (n, 5)
    assert list(data.columns) == ["temp", "humidity", "wind", "hour", "pressure_hpa"]


@pytest.mark.property
@settings(max_examples=25)
@given(n=st.integers(min_value=1, max_value=100), seed=st.integers(min_value=0, max_value=1000))
def test_generate_deterministic(n, seed):
    # с одинаковым seed данные одинаковые типа
    d1 = generate_pressure_data(n, seed=seed)
    d2 = generate_pressure_data(n, seed=seed)
    assert d1.equals(d2)


@pytest.mark.property
@settings(max_examples=25)
@given(n=st.integers(min_value=1, max_value=100))
def test_pressure_range(n):
    # давление адекватное типа 950..1050 гПа
    data = generate_pressure_data(n, seed=42)
    assert data["pressure_hpa"].min() > 950.0
    assert data["pressure_hpa"].max() < 1050.0


@pytest.mark.unit
def test_generate_zero_raises():
    # n=0 это ошибка
    with pytest.raises(ValueError):
        generate_pressure_data(0)