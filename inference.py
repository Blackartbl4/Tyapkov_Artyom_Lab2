import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Добавляем корень проекта в sys.path, чтобы joblib всегда находил modules.preprocessing
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import modules.preprocessing  # noqa: E402, F401


def main(test_path: str) -> None:
    test_file = Path(test_path)
    if not test_file.exists():
        raise FileNotFoundError(f"Тестовый файл не найден: {test_path}")

    # 1. Читаем сырую тестовую выборку в исходном формате (\t и utf-8-sig)
    df_test = pd.read_csv(test_file, sep="\t", encoding="utf-8-sig")

    target_col = "rent_rub"
    if target_col not in df_test.columns:
        raise ValueError(f"В тестовом файле отсутствует целевая колонка '{target_col}'")

    y_test = df_test[target_col]
    X_test = df_test.drop(columns=[target_col])

    # 2. Загружаем единый обученный Pipeline (очистка + препроцессинг + модель)
    model_path = PROJECT_ROOT / "models" / "best_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    model = joblib.load(model_path)

    # 3. Получаем прогнозы через predict
    preds = model.predict(X_test)

    # 4. Считаем R2, MAE, RMSE на всём тесте
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

    metrics_line = f"R2={r2:.4f}|MAE={mae:.2f}|RMSE={rmse:.2f}"
    print("Метрики на тесте:", metrics_line)

    # 5. Сохраняем копию тестовой таблицы с колонкой predict в ту же папку
    df_out = df_test.copy()
    df_out["predict"] = preds
    predicts_path = test_file.parent / f"{test_file.stem}_predicts.csv"
    df_out.to_csv(predicts_path, sep="\t", encoding="utf-8-sig", index=False)

    # 6. Сохраняем метрики в одну строку строго по формату ТЗ
    metrics_path = test_file.parent / f"{test_file.stem}_metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(metrics_line)

    print(f"Предсказания сохранены: {predicts_path}")
    print(f"Метрики сохранены:      {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Инференс модели цены аренды на сырых тестовых данных")
    parser.add_argument("--test_path", type=str, required=True, help="Путь к сырому тестовому csv-файлу")
    args = parser.parse_args()
    main(args.test_path)