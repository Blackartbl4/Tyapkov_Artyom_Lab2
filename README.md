# Лабораторная работа №2. Модель цены аренды квартиры («Квартал»)

**Выполнил:** Тяпков Артём  
**Вариант:** 32  

## 1. Настройка окружения и запуск
* **Версия Python:** 3.12
* **Создание и активация виртуального окружения:**
  * Windows (PowerShell):
    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    ```
  * Linux / macOS:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```
* **Откуда запускать Jupyter:** запускать `jupyter lab` (или открывать проект в VS Code) необходимо из **корня репозитория** (`Tyapkov_Artyom_Lab2/`), чтобы корректно работал импорт `from modules.preprocessing import ...` (в ноутбуках также настроено автоопределение `PROJECT_ROOT`).

## 2. Порядок запуска ноутбуков и скриптов
1. Поместить исходные файлы варианта (`rent_v32.csv` и `data_description_v32.md`) в папку `data/raw/`.
2. Последовательно выполнить ноутбуки:
   1. `notebooks/01_preparation.ipynb` — первичный аудит сырого файла (`\t`, `utf-8-sig`), удаление дублей и пустых `rent_rub`, отделение сырого теста в `data/interim/rent_v32_test_raw.csv`, сплит на `train`/`val` (`RANDOM_STATE = 43`), EDA и анализ пропусков/выбросов.
   2. `notebooks/02_feature_engineering.ipynb` — проверка логарифмирования признаков, сборка и обучение `sklearn.Pipeline` (на основе кастомного класса из `modules/preprocessing.py`), сохранение обработанных выборок в `data/processed/` и препроцессора в `models/preprocessor.joblib`.
   3. `notebooks/03_modeling.ipynb` — обучение Baseline (`DummyRegressor`) и моделей (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `KNN`, `DecisionTree`, `SVR`, `MLPRegressor`), подбор гиперпараметров через `GridSearchCV`, выбор лучшей модели по `MAE`, интерпретация (`coef_` и `permutation_importance`), анализ остатков и сохранение итогового конвейера в `models/best_pipeline.joblib`.
3. Запустить инференс на сырых тестовых данных:
   ```bash
   python inference.py --test_path data/interim/rent_v32_test_raw.csv

## 3. Структура репозитория
* `README.md` — инструкция по запуску, структура проекта и итоговые результаты.
* `requirements.txt` — список библиотек с зафиксированными версиями.
* `inference.py` — CLI-скрипт для предсказания на сыром тестовом файле (`--test_path`) и расчёта метрик.
* `modules/` — вынесенный код предобработки:
  * `__init__.py` — инициализация пакета;
  * `preprocessing.py` — трансформер `ApartmentCleaner` (очистка текста ремонта, перестановка битых этажей и площадей, заполнение кухонь/жилой по пятилеткам и комнатам, восстановление `total_area > 200`, генерация признаков) и функция `build_preprocessor`.
* `notebooks/` — ноутбуки подготовки данных и моделирования (`01_preparation.ipynb`, `02_feature_engineering.ipynb`, `03_modeling.ipynb`).
* `models/` — сохранённые артефакты `.joblib`:
  * `preprocessor.joblib` — обученный пайплайн предобработки;
  * `best_pipeline.joblib` — единый сквозной `Pipeline` (очистка + `IterativeImputer` + `OneHotEncoder` + `PolynomialFeatures(2)` + `TransformedTargetRegressor(log1p)` + `Lasso`).
* `data/` *(не отслеживается Git)* — `raw/` (сырые данные), `interim/` (сплиты и сырой тест), `processed/` (подготовленные выборки).

## 4. Итоговая модель и качество на тесте
* **Выбранная модель:** `Poly2 + Lasso (alpha=0.0005)` с логарифмированием таргета (`log1p`/`expm1`), `OneHotEncoder` и `IterativeImputer` (с обрезкой перехлёста кухонь).
* **Качество на очищенной валидации (`y_val_fixed`):** `MAE = 3274.9 ₽`, `RMSE = 4784.5 ₽`, `R² = 0.9147`.
* **Качество на отложенном сыром тесте (`rent_v32_test_raw.csv`):**
  * **R²:** `0.8508`
  * **MAE:** `3528.12 ₽`
  * **RMSE:** `5947.05 ₽`
  *(Небольшое снижение R² на сыром тесте по сравнению с очищенной валидацией связано с ~1% объявлений, где целевая переменная в сыром файле указана в тыс. руб. `< 1000`).*

## 5. Использование ИИ-ассистентов
В этой лабе я старался больше сам управлять процессом, то есть чаще самостоятельно принимал решения, исполнение оставил на ии. В некоторых моментах уточнял у ии, что стоит сделать и как поступить в ситуациях, где я затруднялся сам прийти к хорошему решению.