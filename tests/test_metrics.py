import pytest

from mlops_basics import mae, rmse


@pytest.mark.unit
def test_rmse_identical():
    
    assert rmse([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


@pytest.mark.unit
def test_mae_identical():
    assert mae([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


@pytest.mark.unit
def test_rmse_known_value():

    assert rmse([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) == pytest.approx(1.0)


@pytest.mark.unit
def test_mae_known_value():

    assert mae([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) == pytest.approx(1.0)


@pytest.mark.unit
def test_rmse_lengths_differ():

    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])


@pytest.mark.unit
def test_mae_lengths_differ():
    with pytest.raises(ValueError):
        mae([1.0, 2.0], [1.0])


@pytest.mark.unit
def test_rmse_empty():
    with pytest.raises(ValueError):
        rmse([], [])


@pytest.mark.unit
def test_mae_empty():
    with pytest.raises(ValueError):
        mae([], [])