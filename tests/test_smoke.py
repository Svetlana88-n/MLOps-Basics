import pytest

from mlops_basics import mae, rmse


@pytest.mark.smoke
def test_metrics_work():
    # девочки (метрики), вы не упали 
    result_rmse = rmse([1.0, 2.0, 3.0], [1.1, 2.1, 3.1])
    result_mae = mae([1.0, 2.0, 3.0], [1.1, 2.1, 3.1])
    assert result_rmse > 0
    assert result_mae > 0


@pytest.mark.smoke
def test_generate_works():
    # работу работаемы
    from mlops_basics.data import generate_pressure_data

    data = generate_pressure_data(10, seed=42)
    assert len(data) == 10