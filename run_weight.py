#!/usr/bin/env python
"""Clean entrypoint for East African Dairy Weight / Heart Girth ML pipeline."""

import pickle
import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, r_regression

from dairy_ml_pipeline.constants import (
    BREED_COMP_MAP,
    BREED_GROUP_MAP,
    BREED_MAP,
    COUNTRY_MAP,
    FARM_MAP,
    R_EARTH_KM,
)
from dairy_ml_pipeline.geo_utils import (
    build_df_balltree_surface,
    build_weather_balltree_surface,
    extract_ndvi_coordinates,
    mk_point,
    nearest_station_surface,
)
from dairy_ml_pipeline.preprocessing import (
    expand_feeding_events,
    select_features_pycaret_ready,
)
from dairy_ml_pipeline.trainer import train_ml_model

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("WeightMLExp")

CFG = dict(
    target="Weight(cm)",
    group_col="animalId",
    seed=42,
    holdout_frac=0.2,
    setup_folds=5,
    tune_sample=80_000,
    tune_folds=3,
    n_trials=30,
    shap_sample=2_000,
    pfi_sample=10_000,
    finalize=True,
    run_baseline_comparison=True,
    compare_n_top=8,
    compare_sort="R2",
    compare_exclude=[],
    compare_budget_min=None,
)


def prepare_weight_dataset():
    base_data = "/data/hagasi_userdata/home_directory_overflow_02092025/adggEda"
    with open(f"{base_data}/data/UpdatedAnimals.pkl", "rb") as f:
        animals = pickle.load(f)
    with open(f"{base_data}/data/Updatedfarms.pkl", "rb") as f:
        farm_data = pickle.load(f)
    with open(f"{base_data}/media/weather2000_2025.pkl", "rb") as f:
        weather = pickle.load(f)
    with open(f"{base_data}/data/UpdatedWeight.pkl", "rb") as f:
        weight_data = pickle.load(f)
    with open(f"{base_data}/data/UpdatedFeeding.pkl", "rb") as f:
        feeding = pickle.load(f)

    farm_data["geometry"] = farm_data.apply(mk_point, axis=1)
    farm_data = farm_data[farm_data["geometry"].notna()].copy()

    wtree = build_weather_balltree_surface(weather)
    ndvi_df = extract_ndvi_coordinates()
    wtree2 = build_df_balltree_surface(ndvi_df)

    nearest = farm_data["geometry"].apply(lambda p: nearest_station_surface(wtree, p))
    farm_data["nearest_weather_coords"] = nearest.apply(lambda t: t[0])
    farm_data["nearest_weather_dist_km"] = nearest.apply(lambda t: t[1])

    q = np.radians(np.c_[farm_data["latitude"].astype(float), farm_data["longitude"].astype(float)])
    dist_rad, idx = wtree2["tree"].query(q, k=1)
    farm_data["nearest_ndvi_coords"] = [tuple(c) for c in wtree2["coords"][idx[:, 0]]]
    farm_data["nearest_ndvi_dist_km"] = dist_rad[:, 0] * R_EARTH_KM

    # Process Weight Events
    weight_sub = weight_data[["eventType", "eventDate", "animalId", "additionalAttributes", "countryId"]]
    f_weight = weight_sub.merge(
        animals[["id", "farmId", "birthdate", "sex", "mainBreed", "breedComposition"]],
        left_on="animalId", right_on="id", how="left"
    )
    f_weight = f_weight[f_weight["farmId"].notna()]

    uf_weight = f_weight.merge(
        farm_data[[
            "id", "farmType", "latitude", "longitude", "geometry",
            "nearest_ndvi_coords", "nearest_weather_coords",
            "nearest_weather_dist_km", "nearest_ndvi_dist_km"
        ]],
        left_on="farmId", right_on="id", how="left"
    )
    uf_weight["modDate"] = pd.to_datetime(uf_weight["eventDate"], errors="coerce").dt.strftime("%Y%m")
    uf_weight = uf_weight.join(pd.json_normalize(uf_weight["additionalAttributes"]))

    # Expand Feeding Events via shared helper
    feed_full = expand_feeding_events(feeding)

    uf_weight["meventDate_dt"] = pd.to_datetime(uf_weight["eventDate"].str.split("T").str[0], errors="coerce")
    feed_full["mEDate_dt"] = pd.to_datetime(feed_full["eventDate"].str.split("T").str[0], errors="coerce")

    uf_sorted = uf_weight.sort_values(["meventDate_dt", "animalId"])
    feed_sorted = feed_full.sort_values(["mEDate_dt", "animalId"])

    weight_test = pd.merge_asof(
        uf_sorted, feed_sorted, left_on="meventDate_dt", right_on="mEDate_dt",
        by="animalId", direction="backward"
    )

    s2_long = (
        weather.copy()
        .rename_axis(index="modDate", columns=["coordinates", "variable"])
        .stack("coordinates")
        .reset_index()
    )
    merged_weight = weight_test.merge(
        s2_long, left_on=["nearest_weather_coords", "modDate"], right_on=["coordinates", "modDate"], how="left"
    ).drop(columns=["coordinates"])

    merged_weight["meventDate"] = pd.to_datetime(merged_weight["meventDate_dt"], errors="coerce")
    merged_weight["birthdate"] = pd.to_datetime(merged_weight["birthdate"], errors="coerce")
    merged_weight["AgeinMonths"] = (merged_weight["meventDate"].dt.year - merged_weight["birthdate"].dt.year) * 12 + (
        merged_weight["meventDate"].dt.month - merged_weight["birthdate"].dt.month
    )

    merged_weight["countryId_x"] = merged_weight["countryId_x"].map(COUNTRY_MAP)
    merged_weight["mainBreed"] = merged_weight["mainBreed"].map(BREED_MAP).map(BREED_GROUP_MAP)
    merged_weight["farmType"] = merged_weight["farmType"].fillna(0).astype(int).map(FARM_MAP)
    merged_weight["breedComposition"] = merged_weight["breedComposition"].map(BREED_COMP_MAP)

    merged_weight = merged_weight[merged_weight["meventDate"] <= "2025-12-31"]

    # Merge NDVI
    farm_data = farm_data.reset_index(drop=True)
    farm_data["farm_id"] = farm_data.index
    ndvi = pd.read_parquet("/data/hagasi_userdata/NDVI/UpNDVI/farm_ndvi_timeseries.parquet")
    ndvi = ndvi[ndvi["ndvi"].notna()].copy()
    ndvi["date"] = pd.to_datetime(ndvi["date"], errors="coerce")

    id_map = farm_data.drop_duplicates("farm_id").set_index("farm_id")["id"]
    ndvi["farm_key"] = ndvi["farm_id"].map(id_map)
    ndvi = ndvi.dropna(subset=["farm_key", "date"]).drop(columns="farm_id").rename(columns={"farm_key": "farm_id"})
    ndvi["farm_id"] = ndvi["farm_id"].astype(int)
    ndvi = ndvi.sort_values("date")

    mw = merged_weight.rename(columns={"farmId": "farm_id"})
    mw = mw[mw["meventDate"].notna()].copy()
    mw["farm_id"] = mw["farm_id"].astype(int)
    mw = mw.sort_values("meventDate")

    full_merged = pd.merge_asof(
        mw, ndvi, left_on="meventDate", right_on="date", by="farm_id",
        direction="backward", tolerance=pd.Timedelta("7D")
    )

    f_merged = full_merged[[
        "countryId_x", "animalId", "sex", "mainBreed", "breedComposition", "farmType", "524",
        "Concentrate mixes", "Tef straw", "Wheat bran/Furshika", "Wheatshort/Furshikelo",
        "Maize stover", "Wheat straw", "Maize Middling", "Humidity", "Precipitation",
        "SurfaceWetness", "Temperature", "WindDirection", "WindSpeed", "AgeinMonths", "ndvi", "137"
    ]].rename(columns={"countryId_x": "Country", "524": "Water(ltrs)", "137": "Weight(cm)"})

    f_merged = f_merged[f_merged["breedComposition"].notna()].drop_duplicates()
    w_model = f_merged[(f_merged["AgeinMonths"].notna()) & (f_merged["AgeinMonths"].between(0, 144))].copy()
    float_cols = [
        "Humidity", "Precipitation", "SurfaceWetness", "Temperature",
        "WindDirection", "WindSpeed", "Water(ltrs)", "ndvi", "Weight(cm)"
    ]
    w_model[float_cols] = w_model[float_cols].astype(float)
    w_model = w_model[(w_model["Weight(cm)"].notna()) & (w_model["Weight(cm)"].between(80, 277))]
    return w_model[w_model["ndvi"].notna()]


def main():
    dataframe = prepare_weight_dataset()
    experiments = {
        "v7Colorfixall_features20_Weightv2_NDVIoptimised": [
            "Country", "animalId", "sex", "mainBreed", "breedComposition", "farmType",
            "Water(ltrs)", "Concentrate mixes", "Tef straw", "Wheat bran/Furshika",
            "Wheatshort/Furshikelo", "Maize stover", "Wheat straw",
            "Maize Middling", "Humidity", "Precipitation", "Temperature",
            "AgeinMonths", "ndvi", "WindDirection", "WindSpeed", "Weight(cm)",
        ],
    }

    target_col, group_col = CFG["target"], CFG["group_col"]
    for run_name, candidate_cols in experiments.items():
        valid_cols = [c for c in candidate_cols if c in dataframe.columns]
        if target_col not in valid_cols or group_col not in valid_cols:
            continue

        original_rows = len(dataframe)
        df_subset = dataframe[valid_cols].dropna(thresh=16)

        groups_s = df_subset[group_col]
        X = df_subset.drop(columns=[target_col, group_col])
        y = df_subset[target_col]

        selector = SelectKBest(r_regression, k=20)
        X_final, y_final = select_features_pycaret_ready(X, y, selector)
        df_filtered = pd.concat([X_final, groups_s, y_final], axis=1)

        if len(df_filtered) >= 10:
            train_ml_model(
                dataframe=df_filtered,
                cols=valid_cols,
                fcols=list(df_filtered.columns),
                cfg=CFG,
                run_name=run_name,
                original_rows=original_rows,
                final_rows=len(df_filtered),
            )


if __name__ == "__main__":
    main()
