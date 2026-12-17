import csv
import random


def make_csv(filename: str = "dataset_titanic_1500.csv", rows: int = 1500) -> None:
    rng = random.Random(42)
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["PassengerId", "Survived", "Pclass", "Sex", "Age", "Fare"])

        for i in range(1, rows + 1):
            pclass = rng.choices([1, 2, 3], weights=[0.24, 0.21, 0.55], k=1)[0]
            sex = rng.choices(["male", "female"], weights=[0.64, 0.36], k=1)[0]

            mean_age = {1: 38.0, 2: 30.0, 3: 25.0}[pclass]
            mean_fare = {1: 82.0, 2: 21.0, 3: 13.5}[pclass]

            age = round(max(1.0, min(80.0, rng.gauss(mean_age, 13.0))), 1)
            fare = round(max(4.0, min(260.0, rng.gauss(mean_fare, 20.0))), 2)

            prob = 0.20 + (0.50 if sex == "female" else 0.0) + (0.15 if pclass == 1 else (-0.08 if pclass == 3 else 0.0))
            prob = max(0.05, min(0.92, prob))
            survived = 1 if rng.random() < prob else 0

            # Добавляем аномалии и пропуски (пустые ячейки -> NaN при чтении в pandas)
            if i % 95 == 0:
                age = -5.0 if i % 190 == 0 else 135.0
            if i % 110 == 0:
                fare = -15.0 if i % 220 == 0 else 650.0
            if i % 7 == 0:
                age = ""
            if i % 20 == 0:
                fare = ""

            writer.writerow([i, survived, pclass, sex, age, fare])


if __name__ == "__main__":
    make_csv()
    print("Готово: dataset_titanic_1500.csv")