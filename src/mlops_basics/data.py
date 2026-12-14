import numpy as np
import pandas as pd


def generate_pressure_data(n, seed=2025, noise_std=0.5):
    # Генерируем n строк синтетики
    if n <= 0:
        raise ValueError("n должно быть больше 0")

    rng = np.random.default_rng(seed)

    # признаки
    temp = rng.normal(loc=15.0, scale=8.0, size=n)       
    humidity = rng.uniform(30.0, 90.0, size=n)            
    wind = rng.uniform(0.0, 15.0, size=n)                
    hour = rng.integers(0, 24, size=n).astype(float)     

    daily_wave = 1.5 * np.sin(2.0 * np.pi * hour / 24.0)
    pressure = (
        1013.0
        - 0.25 * temp
        - 0.05 * humidity
        + 0.10 * wind
        + daily_wave
        + rng.normal(0.0, noise_std, size=n)
    )

    data = pd.DataFrame({
        "temp": temp,
        "humidity": humidity,
        "wind": wind,
        "hour": hour,
        "pressure_hpa": pressure,
    })
    return data