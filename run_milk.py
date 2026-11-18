#!/usr/bin/env python
"""Clean entrypoint for East African Dairy Milk Yield ML pipeline."""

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
)
from dairy_ml_pipeline.geo_utils import (
    build_weather_balltree_surface,
    mk_point,
    nearest_station_surface,
)
from dairy_ml_pipeline.preprocessing import (
    expand_feeding_events,
    select_features_pycaret_ready,
)
from dairy_ml_pipeline.trainer import train_ml_model

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("MilkMLExp")

CFG = dict(
    target="TotalMilk",
    group_col="animalid",
    seed=42,
    holdout_frac=0.2,
    setup_folds=5,
    tune_sample=80_000,
    tune_folds=3,
    n_trials=30,
    shap_sample=2_000,
    pfi_sample=10_000,
    finalize=True,
    run_baseline_comparison=False,
)


def prepare_milk_dataset():
    base_data = "/data/hagasi_userdata/home_directory_overflow_02092025/adggEda"
    with open(f"{base_data}/data/UpdatedAnimals.pkl", "rb") as f:
        animals = pickle.load(f)
    with open(f"{base_data}/data/Updatedfarms.pkl", "rb") as f:
        farm_data = pickle.load(f)
    with open(f"{base_data}/media/weather2000_2025.pkl", "rb") as f:
        weather = pickle.load(f)
    with open(f"{base_data}/data/AllEvents.pkl", "rb") as f:
        all_events = pickle.load(f)

    # Expand feeding events via shared helper
    feed_full = expand_feeding_events(all_events[all_events["eventType"] == 17])
    feed_full["mEDate"] = pd.to_datetime(feed_full["eventDate"].str.split("T").str[0], errors="coerce")
    feed_sorted = feed_full.dropna(subset=["mEDate", "animalId"]).copy()
    feed_sorted["animalid"] = feed_sorted["animalId"].astype(int).astype(str)
    feed_sorted = feed_sorted.sort_values(by=["mEDate", "animalid"]).reset_index(drop=True)

    # Read test-day country CSVs
    icolumns = [
        "animalid", "Farm_id", "milkdate", "MilkAM", "MilkMidDay", "MilkPM",
        "TotalMilk", "Days_In_Milk", "MilkFat", "MilkProt", "Lactose", "SCC",
        "Urea", "HeartGirth", "BodyLength", "Weight", "estimated_weight",
        "Bodyscore", "LactNo", "TestDayNumber", "birthdate", "farmtype",
    ]
    country_files = [
        ("../Part1_15-testdayUganda-20260717_134641-P_v3.1.csv", 15),
        ("../Part2_15-testdayUganda-20260717_134641-P_v3.1.csv", 15),
        ("../12-testday-Ethiopia20260717_135213-P_v3.1.csv", 12),
        ("../Part1_11-testdayKenya-20260717_133215-P_v3.1.csv", 11),
        ("../Part2_11-testdayKenya-20260717_133215-P_v3.1.csv", 11),
    ]
    dfs = []
    for path, cid in country_files:
        df = pd.read_csv(path, low_memory=False)[icolumns].copy()
        df["Country_ID"] = cid
        dfs.append(df)

    # Process Tanzania
    tz = pd.read_csv("../testday_country_TZ.csv", low_memory=False)
    tz["Calvdate"] = pd.to_datetime(tz["Calvdate"], format="%d/%m/%Y", errors="coerce")
    tz["milkdate"] = pd.to_datetime(tz["milkdate"], format="%d/%m/%Y", errors="coerce")
    tz["Days_In_Milk"] = (tz["milkdate"] - tz["Calvdate"]).dt.days
    tz["animalid"] = tz["Animal_ID"]
    tz["MilkMidDay"] = tz["MilkNoon"]

    tz = tz[[
        "animalid", "milkdate", "MilkAM", "Days_In_Milk", "MilkMidDay", "MilkPM",
        "TotalMilk", "MilkFat", "MilkProt", "Lactose", "SCC", "Urea",
        "HeartGirth", "Weight", "estimated_weight", "Bodyscore", "LactNo", "Country_ID",
    ]]
    tz = pd.merge(tz, animals[["id", "birthdate", "farmId"]], left_on="animalid", right_on="id")
    tz["Farm_id"] = tz["farmId"]
    tz2 = pd.merge(tz, farm_data[["id", "farmType"]], left_on="farmId", right_on="id")
    tz2["farmtype"] = tz2["farmType"].astype(int).map(FARM_MAP)
    tz2["birthdate"] = pd.to_datetime(tz2["birthdate"].str.split("T").str[0], errors="coerce").dt.date

    result = pd.concat(dfs + [tz2], ignore_index=True)
    result = pd.merge(result, farm_data[["id", "latitude", "longitude"]], left_on="Farm_id", right_on="id")
    result.drop(columns=["id_x", "id_y", "LactNo", "TestDayNumber", "farmId", "farmType"], inplace=True)
    result = pd.merge(result, animals[["id", "mainBreed", "breedComposition"]], left_on="animalid", right_on="id")

    result["geometry"] = result.apply(mk_point, axis=1)
    wtree = build_weather_balltree_surface(weather)
    nearest = result["geometry"].apply(lambda p: nearest_station_surface(wtree, p))
    result["nearest_weather_coords"] = nearest.apply(lambda t: t[0])
    result["nearest_weather_dist_km"] = nearest.apply(lambda t: t[1])

    result["milkdate"] = pd.to_datetime(result["milkdate"], errors="coerce")
    result["birthdate"] = pd.to_datetime(result["birthdate"], errors="coerce")
    result["AgeinMonths"] = (result["milkdate"].dt.year - result["birthdate"].dt.year) * 12 + (
        result["milkdate"].dt.month - result["birthdate"].dt.month
    )
    result["modDate"] = result["milkdate"].dt.strftime("%Y%m")

    s2_long = (
        weather.copy()
        .rename_axis(index="modDate", columns=["coordinates", "variable"])
        .stack("coordinates")
        .reset_index()
    )
    merged_milk = result.merge(
        s2_long, left_on=["nearest_weather_coords", "modDate"], right_on=["coordinates", "modDate"], how="left"
    ).drop(columns=["coordinates"])

    weather_params = ["Humidity", "Precipitation", "SurfaceWetness", "Temperature", "WindDirection", "WindSpeed"]
    merged_milk[weather_params] = merged_milk[weather_params].astype(float)

    merged_milk["breedComposition"] = merged_milk["breedComposition"].replace(BREED_COMP_MAP)
    merged_milk["Country_ID"] = merged_milk["Country_ID"].replace(COUNTRY_MAP)
    mask_breed = merged_milk["mainBreed"].notna()
    merged_milk.loc[mask_breed, "mainBreed"] = (
        merged_milk.loc[mask_breed, "mainBreed"].astype(int).replace(BREED_MAP).replace(BREED_GROUP_MAP)
    )

    # Merge NDVI
    farm_data2 = farm_data.reset_index(drop=True)
    farm_data2["farm_id"] = farm_data2.index
    ndvi = pd.read_parquet("/data/hagasi_userdata/NDVI/UpNDVI/farm_ndvi_timeseries.parquet")
    ndvi = ndvi[ndvi["ndvi"].notna()].copy()
    ndvi["date"] = pd.to_datetime(ndvi["date"], errors="coerce")

    id_map = farm_data2.drop_duplicates("farm_id").set_index("farm_id")["id"]
    ndvi["farm_key"] = ndvi["farm_id"].map(id_map)
    ndvi = ndvi.dropna(subset=["farm_key", "date"]).drop(columns="farm_id").rename(columns={"farm_key": "farm_id"})
    ndvi["farm_id"] = ndvi["farm_id"].astype(int)
    ndvi = ndvi.sort_values("date")

    mm = merged_milk.rename(columns={"Farm_id": "farm_id"})
    mm = mm[mm["milkdate"].notna()].copy()
    mm["farm_id"] = mm["farm_id"].astype(int)
    mm = mm.sort_values("milkdate")

    full_merged = pd.merge_asof(
        mm, ndvi, left_on="milkdate", right_on="date", by="farm_id",
        direction="backward", tolerance=pd.Timedelta("7D")
    )

    # Merge Feed
    merged_sorted = full_merged.copy()
    merged_sorted["animalid"] = merged_sorted["animalid"].astype(str)
    merged_sorted = merged_sorted.sort_values(by=["milkdate", "animalid"]).reset_index(drop=True)

    milk_final = pd.merge_asof(
        merged_sorted, feed_sorted, left_on="milkdate", right_on="mEDate",
        by="animalid", direction="nearest", tolerance=pd.Timedelta("14D")
    )

    milk_final["Water(ltrs)"] = milk_final["524"].astype(float)
    milk_final = milk_final[(milk_final["TotalMilk"] >= 1) & (milk_final["TotalMilk"] <= 70)]
    milk_final = milk_final[milk_final["Days_In_Milk"].notna()]
    milk_final["Lactation_week"] = (milk_final["Days_In_Milk"] // 7).astype(int)
    milk_final = milk_final[milk_final["milkdate"] <= pd.Timestamp("2025-12-31")]
    milk_final = milk_final[milk_final["Lactation_week"].between(0, 52)]
    return milk_final.rename(columns={"Country_ID": "Country"})


def main():
    dataframe = prepare_milk_dataset()
    experiments = {
        "v5_ColorAll18Features_Milk20FeaturesOptimised": [
            "TotalMilk", "animalid", "Lactation_week", "farmtype", "Country", "mainBreed",
            "breedComposition", "AgeinMonths", "Humidity", "Precipitation", "Temperature",
            "ndvi", "Water(ltrs)", "Concentrate mixes", "Tef straw",
            "Wheat bran/Furshika", "Wheatshort/Furshikelo", "Maize stover",
            "Wheat straw", "Maize Middling", "WindDirection", "WindSpeed",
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
