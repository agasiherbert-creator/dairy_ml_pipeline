"""Geospatial BallTree utilities and NDVI raster coordinate extraction."""

import glob
import os
import numpy as np
import pandas as pd
from osgeo import gdal
from pyproj import CRS, Transformer
from shapely.geometry import Point
from sklearn.neighbors import BallTree

from dairy_ml_pipeline.constants import R_EARTH_KM


def mk_point(row, lon_col="longitude", lat_col="latitude"):
    """Construct a shapely Point from longitude/latitude columns if non-null."""
    if pd.notna(row[lon_col]) and pd.notna(row[lat_col]):
        return Point(float(row[lon_col]), float(row[lat_col]))
    return None


def build_weather_balltree_surface(weather):
    """Build a haversine BallTree from a weather DataFrame with MultiIndex columns."""
    cols0 = list(weather.columns.get_level_values(0))
    lon = np.array([float(t[0]) for t in cols0], dtype=float)
    lat = np.array([float(t[1]) for t in cols0], dtype=float)
    latlon_rad = np.radians(np.c_[lat, lon])
    tree = BallTree(latlon_rad, metric="haversine")
    return {"tree": tree, "tuples": cols0}


def build_df_balltree_surface(df, lat_col="latitude", lon_col="longitude"):
    """Build a haversine BallTree from a standard DataFrame with lat/lon columns."""
    clean_df = df.dropna(subset=[lat_col, lon_col])
    lat = clean_df[lat_col].astype(float).to_numpy()
    lon = clean_df[lon_col].astype(float).to_numpy()
    latlon_rad = np.radians(np.c_[lat, lon])
    tree = BallTree(latlon_rad, metric="haversine")
    return {
        "tree": tree,
        "coords": clean_df[[lat_col, lon_col]].to_numpy(),
        "index": clean_df.index,
    }


def nearest_station_surface(wtree, point):
    """Query nearest weather coordinate tuple and distance in km for a shapely Point."""
    if point is None or not hasattr(point, "x"):
        return (None, np.nan)
    q_rad = np.radians([[float(point.y), float(point.x)]])
    dist_rad, idx = wtree["tree"].query(q_rad, k=1)
    j = int(idx[0, 0])
    return (wtree["tuples"][j], float(dist_rad[0, 0] * R_EARTH_KM))


def extract_ndvi_coordinates(hdf_folder="/data/hagasi_userdata/NDVI/UpNDVI"):
    """Read the first HDF file in hdf_folder and return WGS84 coordinates + NDVI values."""
    hdf_files = glob.glob(os.path.join(hdf_folder, "*.hdf"))
    if not hdf_files:
        raise FileNotFoundError(f"No .hdf files found in {hdf_folder}")

    hdf_file = gdal.Open(hdf_files[0])
    subdatasets = hdf_file.GetSubDatasets()
    ndvi_ds = gdal.Open(subdatasets[0][0])
    ndvi_array = ndvi_ds.ReadAsArray()

    transform = ndvi_ds.GetGeoTransform()
    origin_x, pixel_width, _, origin_y, _, pixel_height = transform
    rows, cols = ndvi_array.shape

    col_indices, row_indices = np.meshgrid(np.arange(cols), np.arange(rows))
    x_coords = origin_x + col_indices * pixel_width
    y_coords = origin_y + row_indices * pixel_height

    flat_ndvi = ndvi_array.flatten()
    flat_x = x_coords.flatten()
    flat_y = y_coords.flatten()

    source_crs = CRS.from_wkt(ndvi_ds.GetProjection())
    target_crs = CRS.from_epsg(4326)
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    flat_lons, flat_lats = transformer.transform(flat_x, flat_y)

    valid_mask = (flat_ndvi >= 0) & (flat_ndvi <= 10000)
    return pd.DataFrame({
        "longitude": np.array(flat_lons)[valid_mask],
        "latitude": np.array(flat_lats)[valid_mask],
        "ndvi": np.array(flat_ndvi)[valid_mask] * 0.0001,
    })
