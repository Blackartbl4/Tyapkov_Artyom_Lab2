import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import KFold

def _clean_renovation(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if "без" in s or "нет" in s or "треб" in s:
        return 0
    if "косм" in s:
        return 1
    if "евро" in s:
        return 2
    if "дизайн" in s or "автор" in s:
        return 3
    return np.nan


def _lookup_group_median(df, col_a, col_b, map_ab, map_fallback_1, fallback_2):
    """Ищет медиану по паре (col_a, col_b), затем по одному признаку, затем общую."""
    keys = list(zip(df[col_a], df[col_b]))
    s_ab = pd.Series([map_ab.get(k, np.nan) for k in keys], index=df.index, dtype=float)
    return s_ab.fillna(map_fallback_1).fillna(fallback_2)


class ApartmentCleaner(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        studio_rooms_value=0.75,
        max_valid_total_area=200.0,
        fix_kitchen_overflow=False,
    ):
        self.studio_rooms_value = studio_rooms_value
        self.max_valid_total_area = max_valid_total_area
        self.fix_kitchen_overflow = fix_kitchen_overflow

    def _base_clean(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy().reset_index(drop=True)

        # 1. Комнаты -> is_studio + rooms_num
        rooms_str = df["rooms"].astype(str).str.strip().str.lower()
        df["is_studio"] = (rooms_str == "студия").astype(int)
        df["rooms_num"] = pd.to_numeric(
            rooms_str.replace({"студия": str(self.studio_rooms_value)}),
            errors="coerce",
        )

        # 2. Этажи: > 25 уменьшаем на 10, затем меняем местами floor > floors_total
        df.loc[df["floor"] > 25, "floor"] -= 10
        mask_fl = df["floor"] > df["floors_total"]
        if mask_fl.any():
            df.loc[mask_fl, ["floor", "floors_total"]] = df.loc[
                mask_fl, ["floors_total", "floor"]
            ].to_numpy()

        # 3. Перестановка площадей (living_area > total_area)
        mask_area = df["living_area"].notna() & (df["living_area"] > df["total_area"])
        if mask_area.any():
            df.loc[mask_area, ["living_area", "total_area"]] = df.loc[
                mask_area, ["total_area", "living_area"]
            ].to_numpy()

        # 4. У не-студий 0.0 в kitchen_area -> NaN
        mask_zero_kit = (df["is_studio"] == 0) & (df["kitchen_area"] == 0)
        df.loc[mask_zero_kit, "kitchen_area"] = np.nan

        # 5. Пятилетка для группового заполнения
        df["_five_year"] = (df["year_built"] // 5) * 5

        # 6. Ремонт и бинарные/порядковые колонки
        df["renovation"] = df["renovation"].apply(_clean_renovation)
        for col in ["elevator", "appliances", "pets_allowed"]:
            df[col] = df[col].astype(str).str.strip().str.lower().map({"да": 1, "нет": 0})

        df["seller_type"] = (
            df["seller_type"].astype(str).str.strip().str.lower().map({"агентство": 1, "собственник": 0})
        )
        df["furniture"] = (
            df["furniture"].astype(str).str.strip().str.lower().map({"нет": 0, "частично": 1, "полностью": 2})
        )
        df["parking"] = (
            df["parking"].astype(str).str.strip().str.lower().map({"нет": 0, "открытая": 1, "подземная": 2})
        )

        # Категории: чистим пробелы и сразу заполняем NaN (безопасно для pandas 3.x)
        for col in ["district", "house_type"]:
            df[col] = df[col].fillna("Неизвестно").astype(str).str.strip()

        return df

    def fit(self, X: pd.DataFrame, y=None):
        df = self._base_clean(X)

        # 1. Медианы кухни по (rooms_num, пятилетка) -> по пятилетке -> общая
        non_st_kit = df[(df["is_studio"] == 0) & df["kitchen_area"].notna()]
        self.kitchen_medians_by_rooms_5yr_ = (
            non_st_kit.dropna(subset=["_five_year"])
            .groupby(["rooms_num", "_five_year"])["kitchen_area"]
            .median()
            .to_dict()
        )
        self.kitchen_medians_by_5yr_ = (
            non_st_kit.dropna(subset=["_five_year"])
            .groupby("_five_year")["kitchen_area"]
            .median()
            .to_dict()
        )
        self.kitchen_median_overall_ = float(non_st_kit["kitchen_area"].median())

        mask_need_kit = (df["is_studio"] == 0) & df["kitchen_area"].isna()
        df.loc[mask_need_kit, "kitchen_area"] = _lookup_group_median(
            df.loc[mask_need_kit],
            "rooms_num",
            "_five_year",
            self.kitchen_medians_by_rooms_5yr_,
            df.loc[mask_need_kit, "_five_year"].map(self.kitchen_medians_by_5yr_),
            self.kitchen_median_overall_,
        )

        # 2. Доли для восстановления битых total_area > 200
        valid_tot = df[df["total_area"] <= self.max_valid_total_area].copy()

        valid_non_st = valid_tot[valid_tot["is_studio"] == 0]
        ratios = (valid_non_st["living_area"] + valid_non_st["kitchen_area"]) / valid_non_st["total_area"]
        ratios = ratios[(ratios >= 0.3) & (ratios <= 1.0)].dropna()
        self.useful_ratio_median_ = float(ratios.median())

        valid_st = valid_tot[valid_tot["is_studio"] == 1]
        st_ratios = (valid_st["living_area"] / valid_st["total_area"]).dropna()
        st_ratios = st_ratios[(st_ratios >= 0.3) & (st_ratios <= 1.0)]
        self.studio_living_ratio_median_ = float(st_ratios.median())

        self.total_area_medians_by_rooms_ = valid_tot.groupby("rooms_num")["total_area"].median().to_dict()
        self.total_area_median_overall_ = float(valid_tot["total_area"].median())

        # 3. Медианы living_area по (rooms_num, пятилетка) -> по rooms_num -> общая
        valid_liv = df[df["living_area"].notna()]
        self.living_medians_by_rooms_5yr_ = (
            valid_liv.dropna(subset=["_five_year"])
            .groupby(["rooms_num", "_five_year"])["living_area"]
            .median()
            .to_dict()
        )
        self.living_medians_by_rooms_ = valid_liv.groupby("rooms_num")["living_area"].median().to_dict()
        self.living_median_overall_ = float(valid_liv["living_area"].median())

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._base_clean(X)

        # 1. Кухня у не-студий: (rooms_num, 5yr) -> 5yr -> общая
        mask_need_kit = (df["is_studio"] == 0) & df["kitchen_area"].isna()
        if mask_need_kit.any():
            df.loc[mask_need_kit, "kitchen_area"] = _lookup_group_median(
                df.loc[mask_need_kit],
                "rooms_num",
                "_five_year",
                self.kitchen_medians_by_rooms_5yr_,
                df.loc[mask_need_kit, "_five_year"].map(self.kitchen_medians_by_5yr_),
                self.kitchen_median_overall_,
            )

        # 2. Восстановление total_area > 200 (ДО расчёта кухни студий!)
        mask_big = df["total_area"] > self.max_valid_total_area
        if mask_big.any():
            rec_non_st = mask_big & (df["is_studio"] == 0) & df["living_area"].notna()
            df.loc[rec_non_st, "total_area"] = (
                df.loc[rec_non_st, "living_area"] + df.loc[rec_non_st, "kitchen_area"]
            ) / self.useful_ratio_median_

            rec_st = mask_big & (df["is_studio"] == 1) & df["living_area"].notna()
            df.loc[rec_st, "total_area"] = df.loc[rec_st, "living_area"] / self.studio_living_ratio_median_

            need_fb = mask_big & df["living_area"].isna()
            if need_fb.any():
                df.loc[need_fb, "total_area"] = (
                    df.loc[need_fb, "rooms_num"]
                    .map(self.total_area_medians_by_rooms_)
                    .fillna(self.total_area_median_overall_)
                )

        # 3. Кухня у студий = 1/6 от починенной total_area
        mask_studio_kit = (df["is_studio"] == 1) & df["kitchen_area"].isna()
        if mask_studio_kit.any():
            df.loc[mask_studio_kit, "kitchen_area"] = df.loc[mask_studio_kit, "total_area"] / 6.0

        # 4. Жилая площадь: (rooms_num, 5yr) -> rooms_num -> общая
        mask_need_liv = df["living_area"].isna()
        if mask_need_liv.any():
            df.loc[mask_need_liv, "living_area"] = _lookup_group_median(
                df.loc[mask_need_liv],
                "rooms_num",
                "_five_year",
                self.living_medians_by_rooms_5yr_,
                df.loc[mask_need_liv, "rooms_num"].map(self.living_medians_by_rooms_),
                self.living_median_overall_,
            )

        # 5. Опциональное сжатие кухни при перехлёсте
        if self.fix_kitchen_overflow:
            mask_over = (df["is_studio"] == 0) & ((df["living_area"] + df["kitchen_area"]) > df["total_area"])
            if mask_over.any():
                df.loc[mask_over, "kitchen_area"] = np.maximum(
                    4.0, df.loc[mask_over, "total_area"] - df.loc[mask_over, "living_area"]
                )

        # 6. Новые признаки
        df["house_age"] = 2026 - df["year_built"]
        df["is_first_floor"] = (df["floor"] == 1).astype(int)
        df["is_last_floor"] = (df["floor"] == df["floors_total"]).astype(int)
        df["useful_area_ratio"] = (
            (df["living_area"] + df["kitchen_area"]) / df["total_area"]
        ).clip(0.3, 1.3)
        df["log_response_time"] = np.log1p(df["response_time_hours"].clip(lower=0))
        df["log_total_area"] = np.log1p(df["total_area"].clip(lower=1))
        df["log_living_area"] = np.log1p(df["living_area"].clip(lower=0))
        df["log_kitchen_area"] = np.log1p(df["kitchen_area"].clip(lower=0))
        df["log_distance_to_center"] = np.log1p(df["distance_to_center_km"].clip(lower=0))

        cols_to_drop = ["listing_id", "publication_date", "rooms", "response_time_hours", "year_built", "_five_year"]
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

        return df


NUM_FEATURES = [
    "floors_total", "floor", "elevator", "rooms_num", "is_studio",
    "total_area", "living_area", "kitchen_area", "ceiling_height", "renovation",
    "furniture", "appliances", "balcony", "parking", "metro_distance_m",
    "distance_to_center_km", "pets_allowed", "seller_type", "photos_count",
    "owner_rating", "house_age", "is_first_floor", "is_last_floor",
    "useful_area_ratio", "log_response_time", "log_total_area",
    "log_living_area", "log_kitchen_area", "log_distance_to_center",
]

CAT_FEATURES = ["district", "house_type"]


def build_preprocessor(
    studio_rooms_value=0.75,
    max_valid_total_area=200.0,
    fix_kitchen_overflow=False,
    cat_encoding="target",
    use_iterative_imputer=False,
    random_state=43,
) -> Pipeline:
    if use_iterative_imputer:
        imputer = IterativeImputer(random_state=random_state, max_iter=10)
    else:
        imputer = SimpleImputer(strategy="median")

    num_pipe = Pipeline([
        ("imputer", imputer),
        ("scaler", StandardScaler()),
    ])

    if cat_encoding == "target":
        cv_splitter = KFold(n_splits=5, shuffle=True, random_state=random_state)
        cat_pipe = Pipeline([
            ("target_enc", TargetEncoder(target_type="continuous", smooth="auto", cv=cv_splitter)),
            ("scaler", StandardScaler()),
        ])
    else:
        cat_pipe = Pipeline([
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    col_transformer.set_output(transform="pandas")

    return Pipeline([
        ("cleaner", ApartmentCleaner(
            studio_rooms_value=studio_rooms_value,
            max_valid_total_area=max_valid_total_area,
            fix_kitchen_overflow=fix_kitchen_overflow,
        )),
        ("features", col_transformer),
    ])