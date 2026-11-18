"""Shared feature imputation, categorical encoding, feed expansion, and selection."""

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

from dairy_ml_pipeline.constants import FEED_MAP


def expand_feeding_events(feeding_df, animal_id_col="animalId"):
    """Normalize additionalAttributes JSON and one-hot encode feed types."""
    feed_sub = feeding_df[[
        "eventDate", "dataCollectionDate", animal_id_col, "regionId",
        "districtId", "wardId", "villageId", "additionalAttributes", "countryId"
    ]].dropna(subset=["additionalAttributes"]).copy()

    feed_attrs = pd.json_normalize(feed_sub["additionalAttributes"])
    feed_sub = feed_sub.reset_index(drop=True)
    feed_full = feed_sub.join(feed_attrs)[["eventDate", animal_id_col, "countryId", "524", "528"]]

    expanded = (
        feed_full["528"]
        .astype(str)
        .str.strip("[]")
        .str.replace('"', "")
        .str.replace("'", "")
        .str.replace(" ", "")
        .str.get_dummies(sep=",")
    )
    if "nan" in expanded.columns:
        expanded = expanded.drop(columns="nan")
    expanded.columns = expanded.columns.map(FEED_MAP)
    return feed_full.join(expanded)


def impute_features(X):
    """Impute numeric columns with median and categorical columns with 'Missing'."""
    X_imputed = X.copy()
    if X_imputed.columns.duplicated().any():
        dupes = X_imputed.columns[X_imputed.columns.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate column names found, fix before imputing: {dupes}")

    numeric_cols = X_imputed.select_dtypes(include=["number"]).columns
    categorical_cols = X_imputed.select_dtypes(exclude=["number"]).columns

    major, minor = (int(v) for v in sklearn_version.split(".")[:2])
    supports_keep_empty = (major, minor) >= (1, 2)

    if len(numeric_cols) > 0:
        all_nan_numeric = X_imputed[numeric_cols].columns[X_imputed[numeric_cols].isna().all()].tolist()
        if supports_keep_empty:
            num_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            X_imputed.loc[:, numeric_cols] = num_imputer.fit_transform(X_imputed[numeric_cols])
        else:
            usable = [c for c in numeric_cols if c not in all_nan_numeric]
            if usable:
                num_imputer = SimpleImputer(strategy="median")
                X_imputed.loc[:, usable] = num_imputer.fit_transform(X_imputed[usable])
            for col in all_nan_numeric:
                X_imputed[col] = 0

    if len(categorical_cols) > 0:
        cat_imputer = SimpleImputer(strategy="constant", fill_value="Missing")
        X_imputed.loc[:, categorical_cols] = cat_imputer.fit_transform(X_imputed[categorical_cols])

    return X_imputed


def encode_categoricals_ordinal(X):
    """Encode non-numeric columns as 1-indexed integers while preserving numerics."""
    X_encoded = X.copy()
    categorical_cols = list(X_encoded.select_dtypes(exclude=["number"]).columns)
    encoder = None
    if categorical_cols:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype="float64")
        X_encoded[categorical_cols] = encoder.fit_transform(X_encoded[categorical_cols]) + 1
    return X_encoded, categorical_cols, encoder


def decode_categoricals_ordinal(X_encoded, selected_categorical_cols, all_categorical_cols, encoder):
    """Invert ordinal encoding back to original categorical strings."""
    X_decoded = X_encoded.copy()
    if not selected_categorical_cols or encoder is None:
        return X_decoded
    for col in selected_categorical_cols:
        col_idx = all_categorical_cols.index(col)
        categories = encoder.categories_[col_idx]
        codes = (X_decoded[col] - 1).astype(int)
        X_decoded[col] = categories[codes]
    return X_decoded


def select_features_pycaret_ready(X, y, selector):
    """Impute, encode, select features via sklearn selector, and decode categoricals."""
    X_imputed = impute_features(X)
    X_encoded, categorical_cols, encoder = encode_categoricals_ordinal(X_imputed)

    selector.fit(X_encoded, y)
    selected_cols = X_encoded.columns[selector.get_support()]
    X_selected_encoded = X_encoded[selected_cols]
    selected_categorical_cols = [c for c in categorical_cols if c in selected_cols]

    X_final = decode_categoricals_ordinal(
        X_selected_encoded, selected_categorical_cols, categorical_cols, encoder
    )
    X_final = pd.DataFrame(X_final, columns=X_selected_encoded.columns, index=X.index)

    if isinstance(y, pd.DataFrame):
        y_final = y.copy()
    else:
        y_name = y.name if isinstance(y, pd.Series) and y.name is not None else "target"
        y_final = pd.DataFrame(y, index=X.index, columns=[y_name])

    return X_final, y_final
