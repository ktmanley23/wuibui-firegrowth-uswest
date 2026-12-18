"""Shared raster extraction. BUI is retained in native units until analysis."""
from contextlib import ExitStack
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from tqdm import tqdm

FT2_TO_M2 = 0.09290304
EPOCHS = [2000, 2005, 2010, 2015, 2020]
BUI_STATS = ['bui_mean', 'bui_median', 'bui_max', 'bui_std', 'bui_p90', 'bui_sum', 'bui_count', 'bui_any']


def epoch(year):
    """Historical nearest-epoch rule, including truncation at 2020."""
    return min(EPOCHS, key=lambda y: abs(y - int(year)))


def values(src, geom, all_touched=False):
    """Read unmasked, finite cells. Outside coverage returns empty, never zero."""
    if geom is None or geom.is_empty:
        return np.array([], dtype=float)
    try:
        a, _ = mask(src, [geom], crop=True, filled=False, all_touched=all_touched, indexes=1)
    except ValueError as exc:
        if 'overlap' in str(exc).lower():
            return np.array([], dtype=float)
        raise
    a = np.asarray(a.compressed(), dtype=float)
    return a[np.isfinite(a)]


def bui_stats(a):
    if not len(a):
        return dict.fromkeys(BUI_STATS, np.nan)
    x = a[a > 0]
    if not len(x):
        return dict.fromkeys(BUI_STATS, 0.0)
    return dict(zip(BUI_STATS, [x.mean(), np.median(x), x.max(), x.std(), np.percentile(x, 90), x.sum(), len(x), 1]))


def wui_stats(a):
    a = a[a != 0]  # original zonal_stats used nodata=0
    if not len(a):
        return dict.fromkeys([f'pct_cls_{i}' for i in range(1, 9)] + ['tot_wui_p'], np.nan)
    r = {f'pct_cls_{i}': 100 * (a == i).mean() for i in range(1, 9)}
    r['tot_wui_p'] = sum((r[f'pct_cls_{i}'] for i in range(1, 5)))
    return r


def extract_bui(gdf, years, rasters, all_touched=False):
    """One row per input geometry, preserving its index and native BUI units."""
    years = pd.Series(np.asarray(years), index=gdf.index).map(epoch)
    rows = []
    with ExitStack() as stack:
        for y, group in gdf.groupby(years, sort=True):
            src = stack.enter_context(rasterio.open(rasters[y]))
            geoms = group.to_crs(src.crs).geometry
            for idx, geom in tqdm(geoms.items(), total=len(geoms), desc=f'BUI {y}'):
                rows.append(dict(index=idx, bui_year=y, **bui_stats(values(src, geom, all_touched))))
    return pd.DataFrame(rows).set_index('index').reindex(gdf.index)


def extract_wui(gdf, path):
    with rasterio.open(path) as src:
        geoms = gdf.to_crs(src.crs).geometry
        rows = [wui_stats(values(src, g)) for g in tqdm(geoms, desc='WUI')]
    return pd.DataFrame(rows, index=gdf.index)


def extract_covariates(gdf, paths):
    out = pd.DataFrame(index=gdf.index)
    for k, col in [
        ('grass', 'grass_cove'),
        ('shrub', 'shrub_cove'),
        ('tree', 'tree_cover'),
        ('elevation', 'elevation_'),
        ('slope', 'slope_mean'),
        ('aspect', 'aspect_mea')
    ]:
        with rasterio.open(paths[k]) as src:
            geoms = gdf.to_crs(src.crs).geometry
            def summarize(g):
                a = values(src, g, all_touched=k in ['grass', 'shrub', 'tree'])
                if k in ['grass', 'shrub', 'tree']:
                    a = a[(a >= 0) & (a <= 100)]
                return a.mean() if len(a) else np.nan
            out[col] = [summarize(g) for g in tqdm(geoms, desc=k)]
    return out
