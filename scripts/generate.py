import os

from mlops_basics.data import generate_pressure_data


def main():
    data = generate_pressure_data(n=1000, seed=2025, noise_std=0.5)

    os.makedirs("data", exist_ok=True)
    data.to_csv("data/raw.csv", index=False)

    print("кол-во строк", len(data),)
    print("р (ср)=:", round(data["pressure_hpa"].mean(), 2), "hPa")



if __name__ == "__main__":
    main()