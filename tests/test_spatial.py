import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
from preprocessing.spatial import epoch, values, bui_stats, wui_stats
from preprocessing.audit import geometry_check


def test_epoch_and_units():
    assert [epoch(y) for y in [2000, 2002, 2003, 2007, 2008, 2013, 2018, 2025]] == [2000, 2000, 2005, 2005, 2010, 2015, 2020, 2020]
    assert bui_stats(np.array([0, 100, 200]))['bui_sum'] == 300
    assert np.isnan(bui_stats(np.array([]))['bui_sum'])
    assert bui_stats(np.array([0, 0]))['bui_sum'] == 0
    assert np.isclose(wui_stats(np.array([0, 1, 2, 5]))['tot_wui_p'], 200 / 3)


def test_raster_extract(tmp_path):
    f = tmp_path / 'r.tif'
    with rasterio.open(
        f,
        'w',
        driver='GTiff',
        width=2,
        height=2,
        count=1,
        dtype='int16',
        crs=5070,
        transform=from_origin(0, 20, 10, 10),
        nodata=-9999
    ) as r:
        r.write(np.array([[10, 20], [0, -9999]], dtype='int16'), 1)
    with rasterio.open(f) as r:
        assert bui_stats(values(r, box(0, 0, 20, 20)))['bui_sum'] == 30
        assert np.isnan(bui_stats(values(r, box(30, 30, 40, 40)))['bui_sum'])


def test_geometry():
    g = gpd.GeoDataFrame(
        {'id': [1, 1, 1], 'did': [1, 2, 3], 'date': pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-04']), 'dy_ar_km2': [1, 1, 1], 'tot_ar_km2': [3, 3, 3]},
        geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000), box(2000, 0, 3000, 1000)],
        crs=5070
    )
    a = geometry_check(g)
    assert np.allclose(a.geometry_km2, 1)
    assert a.overlap_prior_km2.sum() == 0


def test_date_validation(tmp_path):
    from preprocessing.validation import mtbs_check, feds_check
    g = gpd.GeoDataFrame(
        {'id': [1, 1], 'did': [1, 2], 'date': pd.to_datetime(['2020-01-01', '2020-01-02']), 'ig_date': ['2020-01-01'] * 2, 'dy_ar_km2': [1, 2]},
        geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)],
        crs=5070
    )
    m = gpd.GeoDataFrame({'Ig_Date': ['2020-01-02']}, geometry=[box(0, 0, 2000, 1000)], crs=5070)
    path = tmp_path / 'mtbs.gpkg'
    m.to_file(path, driver='GPKG')
    result = mtbs_check(g, path, tmp_path, {1})
    assert result[0]['n'] == 1 and result[0]['median_signed'] == -1
    pts = g.geometry.centroid.to_crs(4326)
    f = tmp_path / 'feds.csv'
    pd.DataFrame({
        'Lon': pts.x,
        'Lat': pts.y,
        'datetime': ['2020-01-01', '2020-01-02'],
        'in_fline': [True, True]
    }).to_csv(f, index=False)
    r = feds_check(g, {'feds_2020': f}, tmp_path, 1000, {1}, [2020])
    assert r[0]['n'] == 2 and r[0]['within_0_days'] == 1


def test_figure2(tmp_path):
    from src.descriptive_figures import figure2
    d = pd.DataFrame({
        'id': [1, 1, 2, 2],
        'ig_year': [2001, 2001, 2002, 2002],
        'bui_m2': [10, 0, 30, 0],
        'dy_ar_km2': [3, 1, 2, 1],
        'category': ['Both', 'Neither', 'BUI only', 'WUI only']
    })
    e = pd.DataFrame({
        'id': [1, 2],
        'category': ['Both', 'BUI only'],
        'refined_class': ['1_forest', ''],
        'bui_m2': [10, 30]
    })
    figure2(d, e, tmp_path)
    a = pd.read_csv(tmp_path / 'Fig02_annual.csv')
    assert a.total.sum() == 40
    assert (tmp_path / 'Fig02_building_exposure.svg').exists()
