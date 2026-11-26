"""Tests of the Riemann (riemannbnd) astronomic boundary conditions."""


import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xugrid as xu
from pyproj import CRS
from shapely.geometry import LineString

from cht_delft3dfm.boundary_conditions import (
    RIEMANN_MINIMUM_DEPTH,
    G,
    mline2point,
    riemann_astro,
)
from cht_delft3dfm.delft3dfm import Delft3DFM


def _df(rows):
    return pd.DataFrame(
        {"amplitude": [r[1] for r in rows], "phase": [r[2] for r in rows]},
        index=[r[0] for r in rows],
    )


H = 20.0
C = np.sqrt(G / H)  # velocity per metre of water level in a progressive wave


def test_incoming_wave_gives_full_amplitude():
    z = _df([("M2", 1.0, 30.0)])
    u = _df([("M2", C, 30.0)])  # flowing into the model (normal = east)
    v = _df([("M2", 0.0, 0.0)])
    r = riemann_astro(z, u, v, (1.0, 0.0), H)
    assert r.loc["M2", "amplitude"] == pytest.approx(1.0)
    assert r.loc["M2", "phase"] == pytest.approx(30.0)


def test_outgoing_wave_gives_zero():
    z = _df([("M2", 1.0, 30.0)])
    u = _df([("M2", C, 30.0)])
    v = _df([("M2", 0.0, 0.0)])
    # Normal pointing west: the same current flows out of the model
    r = riemann_astro(z, u, v, (-1.0, 0.0), H)
    assert r.loc["M2", "amplitude"] == pytest.approx(0.0, abs=1e-12)


def test_no_current_gives_half_amplitude_and_a0_is_kept():
    z = _df([("A0", 0.3, 0.0), ("M2", 1.0, 100.0)])
    nan = _df([("A0", np.nan, np.nan), ("M2", np.nan, np.nan)])  # land
    r = riemann_astro(z, nan, nan, (0.0, 1.0), H)
    assert r.loc["A0", "amplitude"] == pytest.approx(0.3)
    assert r.loc["M2", "amplitude"] == pytest.approx(0.5)
    assert r.loc["M2", "phase"] == pytest.approx(100.0)


def test_northward_normal_uses_v_and_minimum_depth():
    z = _df([("S2", 0.0, 0.0)])
    u = _df([("S2", 5.0, 0.0)])  # along the boundary: ignored
    v = _df([("S2", 0.4, 90.0)])
    r = riemann_astro(z, u, v, (0.0, 1.0), 0.2)  # shallower than the minimum depth
    expected = 0.5 * 0.4 * np.sqrt(RIEMANN_MINIMUM_DEPTH / G)
    assert r.loc["S2", "amplitude"] == pytest.approx(expected)
    assert r.loc["S2", "phase"] == pytest.approx(90.0)


def _model(tmp_path, epsg, x0, y0, dx, line, depth=H):
    """Small regular FM mesh with a flat bed and a boundary along *line*."""
    model = Delft3DFM(crs=CRS.from_epsg(epsg))
    model.path = str(tmp_path)
    model.grid.build(x0, y0, 4, 4, dx=dx, dy=dx)
    grid = model.grid.data.grid
    model.grid.data["mesh2d_node_z"] = xu.UgridDataArray(
        xr.DataArray(np.full(grid.n_node, -depth), dims=[grid.node_dimension]), grid
    )
    bc = model.boundary_conditions
    bc.gdf = gpd.GeoDataFrame({"name": ["bnd"], "geometry": [line]}, crs=model.crs)
    bc.gdf_points = mline2point(bc.gdf)
    return model


def test_inward_normals_projected(tmp_path):
    # West edge of a 4x4 grid of 100 m cells, drawn from north to south
    line = LineString([(0.0, 400.0), (0.0, 200.0), (0.0, 0.0)])
    bc = _model(tmp_path, 32631, 0.0, 0.0, 100.0, line).boundary_conditions
    np.testing.assert_allclose(bc.inward_normals(), [[1.0, 0.0]] * 3, atol=1e-12)
    np.testing.assert_allclose(bc.depth_at_points(), H)


def test_inward_normals_geographic(tmp_path):
    # Diagonal line just south-west of a grid at 60 N (lon 0 to 0.4, lat 60 to 60.4).
    # In degrees it runs at -45 degrees, but the longitude differences shrink with
    # cos(60) = 0.5, so its true direction is (0.5, -1) and the inward normal (1, 0.5)
    line = LineString([(-0.2, 60.0), (0.0, 59.8)])
    bc = _model(tmp_path, 4326, 0.0, 60.0, 0.1, line).boundary_conditions
    n = np.array([1.0, 0.5]) / np.hypot(1.0, 0.5)
    np.testing.assert_allclose(bc.inward_normals(), [n, n], atol=1e-2)


def test_write_riemann_files(tmp_path, monkeypatch):
    # The files must not depend on the working directory
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    line = LineString([(0.0, 0.0), (0.0, 400.0)])
    model = _model(model_dir, 32631, 0.0, 0.0, 100.0, line)
    bc = model.boundary_conditions
    bc.gdf_points["astro"] = None
    for i in bc.gdf_points.index:
        bc.gdf_points.at[i, "astro"] = _df([("A0", 0.1, 0.0), ("M2", 1.0, 0.0)])
    u = [_df([("A0", 0.0, 0.0), ("M2", C, 0.0)])] * 2
    v = [_df([("A0", 0.0, 0.0), ("M2", 0.0, 0.0)])] * 2
    v[1] = _df([("A0", np.nan, np.nan), ("M2", np.nan, np.nan)])
    u = [u[0], v[1]]  # second point on land
    missing = bc.set_riemann_astro(u, v)
    assert missing == [bc.gdf_points["name"].iloc[1]]
    np.testing.assert_allclose(bc.gdf_points["astro"].iloc[0].amplitude, [0.1, 1.0])
    np.testing.assert_allclose(bc.gdf_points["astro"].iloc[1].amplitude, [0.1, 0.5])

    bc.write_bnd()
    bc.write_boundary_conditions_astro()
    bc.write_ext_wl()
    bc.write_ext_wl()  # writing again replaces the boundary instead of adding one
    assert bc.bcafile == "riemann_astro.bc"
    with open(model_dir / "riemann_astro.bc") as f:
        text = f.read()
    assert "riemannbnd amplitude" in text and "waterlevelbnd" not in text
    with open(model_dir / "bnd_new.ext") as f:
        ext = f.read()
    assert ext.count("[Boundary]") == 1
    assert "riemannbnd" in ext
    # Paths relative to the .ext file
    assert "locationFile = bnd.pli" in ext
    assert "forcingFile  = riemann_astro.bc" in ext

    # Back to a water level boundary: the same polyline gets waterlevelbnd
    bc.set_boundary_type("waterlevel")
    bc.write_boundary_conditions_astro()
    bc.write_ext_wl()
    with open(model_dir / "bnd_new.ext") as f:
        ext = f.read()
    assert ext.count("[Boundary]") == 1 and "waterlevelbnd" in ext
    assert "forcingFile  = waterlevel_astro.bc" in ext
