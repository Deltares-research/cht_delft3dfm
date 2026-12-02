"""Attribute files and the grid of a Delft3D-FM model that is read from disk."""

import os

import geopandas as gpd
from pyproj import CRS
from shapely.geometry import LineString, Point, box

from cht_delft3dfm import Delft3DFM


def _model(path) -> Delft3DFM:
    model = Delft3DFM(crs=CRS(4326))
    model.path = str(path)
    return model


def _xyn(name: str):
    from hydrolib.core.dflowfm.xyn.models import XYNModel

    xyn = XYNModel()
    xyn.filepath = name
    return xyn


def test_observation_points_follow_the_model_input(tmp_path):
    os.chdir(tmp_path)
    model = _model(tmp_path)
    model.observation_points.gdf = gpd.GeoDataFrame(
        {"name": ["a", "b"], "long_name": [None, None]},
        geometry=[Point(1.0, 51.0), Point(2.0, 52.0)],
        crs=4326,
    )
    model.input.output.obsfile = [_xyn("points.xyn")]
    model.observation_points.write()
    assert (tmp_path / "points.xyn").exists()

    # read back
    other = _model(tmp_path)
    other.input.output.obsfile = [_xyn("points.xyn")]
    other.observation_points.read()
    assert list(other.observation_points.gdf["name"]) == ["a", "b"]

    # a model without observation file has no points, also when the object
    # held points before (a model that is opened over another one)
    other.input.output.obsfile = None
    other.observation_points.read()
    assert len(other.observation_points.gdf) == 0

    # a file that is not there is skipped, the others are read
    other.input.output.obsfile = [_xyn("missing.xyn"), _xyn("points.xyn")]
    other.observation_points.read()
    assert list(other.observation_points.gdf["name"]) == ["a", "b"]

    # all points removed: the model no longer refers to the file
    model.observation_points.gdf = gpd.GeoDataFrame()
    model.observation_points.write()
    assert not model.input.output.obsfile


def test_thin_dams_and_cross_sections_do_not_survive_another_model(tmp_path):
    model = _model(tmp_path)
    lines = gpd.GeoDataFrame(
        {"name": ["line"]}, geometry=[LineString([(1.0, 51.0), (2.0, 52.0)])], crs=4326
    )
    model.thin_dams.gdf = lines.copy()
    model.cross_sections.gdf = lines.copy()
    # nothing in the input: nothing after reading
    model.thin_dams.read()
    model.cross_sections.read()
    assert len(model.thin_dams.gdf) == 0
    assert len(model.cross_sections.gdf) == 0


def test_grid_that_is_read_can_be_refined(tmp_path):
    os.chdir(tmp_path)
    model = _model(tmp_path)
    model.grid.build(x0=0.0, y0=50.0, nmax=10, mmax=10, dx=0.1, dy=0.1)
    model.input.geometry.netfile.filepath = "flow_net.nc"
    model.grid.write()
    n_built = model.grid.data.grid.n_face

    other = _model(tmp_path)
    other.input.geometry.netfile.filepath = "flow_net.nc"
    other.grid.read()
    assert other.grid.data.grid.n_face == n_built
    # what build() sets, and the refinement needs
    assert other.grid.mk is not None
    assert other.grid.min_edge_size == 500
    assert other.grid.lon_min < other.grid.lon_max
    assert other.grid.lat_min < other.grid.lat_max

    other.grid.min_edge_size = 2000.0
    polygon = gpd.GeoDataFrame(geometry=[box(0.3, 50.3, 0.6, 50.6)], crs=4326)
    other.grid.refine_polygon(polygon)
    assert other.grid.data.grid.n_face > n_built


def test_grid_is_read_from_the_folder_of_the_model(tmp_path):
    """Not from the working directory, which can have a grid file of its own."""
    here, there = tmp_path / "here", tmp_path / "there"
    for folder, cells in ((here, 4), (there, 8)):
        folder.mkdir()
        os.chdir(folder)
        model = _model(folder)
        model.grid.build(x0=0.0, y0=0.0, nmax=cells, mmax=cells, dx=0.1, dy=0.1)
        model.input.geometry.netfile.filepath = "flow_net.nc"
        model.grid.write()
        model.write_input_file(str(folder / "flow.mdu"))
    built = model.grid.data.grid.n_face

    # the working directory is the folder of the small model
    os.chdir(here)
    other = _model(there)
    other.read_input_file(str(there / "flow.mdu"))
    other.read_attribute_files()
    assert other.grid.data.grid.n_face == built

