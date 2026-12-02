"""Delft3D-FM unstructured grid: build, refine, read, write, and overlay utilities."""

import os
import time
import warnings
from typing import Optional

import geopandas as gpd
import numpy as np
import shapely
import xarray as xr
import xugrid as xu
from matplotlib import path
from pyproj import CRS, Transformer
from shapely.geometry import box
from scipy.interpolate import RegularGridInterpolator

np.warnings = warnings

import dfm_tools as dfmt
import pandas as pd

from .map_overlay import ElevationOverlay, GridElevation, MeshOverlay


class Delft3DFMGrid:
    """Unstructured grid handler for Delft3D-FM models.

    Parameters
    ----------
    model : Delft3DFM
        Parent model instance.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.x0 = None
        self.y0 = None
        self.nmax = None
        self.mmax = None
        self.data = None
        self.exterior = gpd.GeoDataFrame()
        self.refinement_depth = False
        self.refinement_polygon = []
        self.min_edge_size = None
        self._elevation_overlay = ElevationOverlay()
        self._mesh_overlay = MeshOverlay()
        self.elevation = GridElevation(self)

    def read(self, file_name: Optional[str] = None) -> None:
        """Read an unstructured grid from a NetCDF file.

        Parameters
        ----------
        file_name : str, optional
            Path to the NetCDF grid file.  If ``None``, the path is taken from
            the model input configuration.
        """
        if file_name is None:
            if not self.model.input.geometry.netfile.filepath:
                self.model.input.geometry.netfile.filepath = "flow_net.nc"
            file_name = os.path.join(
                self.model.path, self.model.input.geometry.netfile.filepath
            )
        elif not os.path.isabs(file_name) and getattr(self.model, "path", None):
            # A name from the model input is relative to the folder of the
            # model, not to the working directory: a model that is opened from
            # another folder got the grid file of the working directory
            in_model_folder = os.path.join(self.model.path, file_name)
            if os.path.exists(in_model_folder):
                file_name = in_model_folder
        self.data = xu.open_dataset(file_name)
        self.data.close()
        self.type = next(iter(self.data.sizes))
        self.nr_cells = self.data.sizes[self.type]
        self.get_exterior()
        # What build() sets and the refinement, connect and delete methods use,
        # so that a grid that was read can be worked on like one that was built
        try:
            xmin, ymin, xmax, ymax = [float(v) for v in self.data.grid.bounds]
            self.lon_min, self.lat_min, self.lon_max, self.lat_max = xmin, ymin, xmax, ymax
            self.mk = self.data.grid.meshkernel
        except Exception as e:
            print(f"Could not prepare the grid for editing: {e}")
        if self.min_edge_size is None:
            self.min_edge_size = 500
        # xugrid >= 0.15.3 renamed ``projected`` to ``is_projected``
        grid = self.data.grid
        is_projected = getattr(grid, "is_projected", None)
        if is_projected is None:
            is_projected = getattr(grid, "projected")
        if is_projected:
            print("Could not find CRS in netcdf file")
        else:
            self.model.crs = CRS(4326)

    def write(self, file_name: Optional[str] = None, version: int = 0) -> None:
        """Write the grid to a NetCDF file.

        Parameters
        ----------
        file_name : str, optional
            Output file path.  If ``None``, the path is taken from the model
            input configuration.
        version : int, optional
            File format version flag (currently unused, default ``0``).
        """
        if file_name is None:
            if not self.model.input.geometry.netfile.filepath:
                self.model.input.geometry.netfile.filepath = "flow_net.nc"
            file_name = os.path.join(
                self.model.path, self.model.input.geometry.netfile.filepath
            )
        attrs = self.data.attrs
        ds = self.data.ugrid
        ds.attrs = attrs
        ds.to_netcdf(file_name)

    def build(
        self,
        x0: float,
        y0: float,
        nmax: int,
        mmax: int,
        dx: float = 0.1,
        dy: float = 0.1,
        bathymetry_list=None,
        data_catalog=None,
        refinement_depth: int = 0,
        refinement_polygon=None,
        min_edge_size: float = 500,
    ) -> None:
        """Build a new base grid and optionally apply refinement and bathymetry.

        Parameters
        ----------
        x0 : float
            Longitude of the south-west corner.
        y0 : float
            Latitude of the south-west corner.
        nmax : int
            Number of rows in the base grid.
        mmax : int
            Number of columns in the base grid.
        dx : float, optional
            Base cell size in the x-direction (default ``0.1``).
        dy : float, optional
            Base cell size in the y-direction (default ``0.1``).
        bathymetry_list : list, optional
            Ordered list of bathymetry dataset descriptors.
        data_catalog : DataCatalog, optional
            HydroMT data catalog used to resolve ``bathymetry_list`` entries.
        refinement_depth : int, optional
            Depth-based refinement level (default ``0``).
        refinement_polygon : gpd.GeoDataFrame, optional
            Polygon GeoDataFrame defining refinement areas.
        min_edge_size : float, optional
            Minimum allowed edge length after refinement (default ``500``).
        """
        print("Building mesh ...")

        self.type = "ugrid"

        start = time.time()

        print("Getting cells ...")

        self.x0 = x0
        self.y0 = y0
        self.dx = dx
        self.dy = dy
        self.nmax = nmax
        self.mmax = mmax
        self.refinement_depth = refinement_depth
        self.refinement_polygon = refinement_polygon
        self.min_edge_size = min_edge_size

        self.lon_min, self.lat_min = x0, y0
        self.lon_max = x0 + mmax * dx
        self.lat_max = y0 + nmax * dy
        self.mk = dfmt.make_basegrid(
            self.lon_min,
            self.lon_max,
            self.lat_min,
            self.lat_max,
            dx=dx,
            dy=dy,
            crs=self.model.crs,
        )
        self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)

        self.refine(bathymetry_list, data_catalog=data_catalog)

        if bathymetry_list:
            self.set_bathymetry(bathymetry_list, data_catalog=data_catalog)
        else:
            print("No depth values assigned. Please select bathymetry ...")

        print(f"Time elapsed : {time.time() - start} s")

    # def get_bathymetry(
    #     self,
    #     bathymetry_sets: list,
    #     data_catalog,
    #     dxmin: Optional[float] = None,
    #     quiet: bool = True,
    # ) -> xr.DataArray:
    #     """Get bathymetry data on a regular grid.

    #     Parameters
    #     ----------
    #     bathymetry_sets : list
    #         List of bathymetry dataset descriptors.
    #     data_catalog : DataCatalog
    #         HydroMT data catalog used to resolve ``bathymetry_sets`` entries.
    #     dxmin : float, optional
    #         Minimum sampling resolution.  Defaults to half the grid cell size.
    #     quiet : bool, optional
    #         Suppress progress messages when ``True`` (default).

    #     Returns
    #     -------
    #     xr.DataArray
    #         Bathymetry values on the requested grid.
    #     """
    #     if not quiet:
    #         print("Getting bathymetry data ...")

    #     if not dxmin:
    #         dxmin = self.dx / 2

    #     geom = gpd.GeoDataFrame(
    #         geometry=[
    #             box(
    #                 self.lon_min - 1,
    #                 self.lat_min - 1,
    #                 self.lon_max + 1,
    #                 self.lat_max + 1,
    #             )
    #         ],
    #         crs=self.model.crs,
    #     )
    #     dxmin_m = dxmin * 111111.0 if self.data.grid.crs.is_geographic else dxmin
    #     zz = None
    #     da = None
    #     for ds in reversed(bathymetry_sets):
    #         name = ds.get("elevation", ds.get("name"))
    #         zmin = ds.get("zmin", -1.0e9)
    #         zmax = ds.get("zmax", 1.0e9)
    #         try:
    #             da = data_catalog.get_rasterdataset(
    #                 name, geom=geom, zoom=(dxmin_m, "metre")
    #             )
    #             vals = da.values.astype(np.float64)
    #             vals[(vals < zmin) | (vals > zmax)] = np.nan
    #             if zz is None:
    #                 zz = vals
    #             else:
    #                 mask = np.isnan(zz)
    #                 zz[mask] = vals[mask]
    #         except Exception:
    #             continue
    #     if zz is None or da is None:
    #         lon_grid = np.arange(self.lon_min - 1, self.lon_max + 1, dxmin)
    #         lat_grid = np.arange(self.lat_min - 1, self.lat_max + 1, dxmin)
    #         zz = np.full((len(lat_grid), len(lon_grid)), np.nan)
    #         return xr.DataArray(
    #             zz, coords={"lat": lat_grid, "lon": lon_grid}, dims=["lat", "lon"]
    #         )
    #     return xr.DataArray(
    #         zz, coords={"lat": da.y.values, "lon": da.x.values}, dims=["lat", "lon"]
    #     )
    def get_bathymetry(
        self,
        bathymetry_sets: list,
        data_catalog,
        dxmin: Optional[float] = None,
        quiet: bool = True,
        ) -> xr.DataArray:
        """Get bathymetry data on a regular grid.

        Parameters
        ----------
        bathymetry_sets : list
            List of bathymetry dataset descriptors.
        data_catalog : DataCatalog
            HydroMT data catalog used to resolve ``bathymetry_sets`` entries.
        dxmin : float, optional
            Minimum sampling resolution.  Defaults to half the grid cell size.
        quiet : bool, optional
            Suppress progress messages when ``True`` (default).

        Returns
        -------
        xr.DataArray
            Bathymetry values on the requested grid.
        """
        if not quiet:
            print("Getting bathymetry data ...")

        if not dxmin:
            dxmin = self.dx / 2

        # Use the actual mesh extent (lon_min etc. only exist after build(),
        # not after reading an existing grid), with a margin.
        xmin, ymin, xmax, ymax = self.data.grid.bounds
        buf = 5 * dxmin
        xmin, ymin, xmax, ymax = xmin - buf, ymin - buf, xmax + buf, ymax + buf
        geom = gpd.GeoDataFrame(
            geometry=[box(xmin, ymin, xmax, ymax)], crs=self.model.crs
        )
        dxmin_m = dxmin * 111111.0 if self.model.crs.is_geographic else dxmin

        # Regular target grid in the MODEL CRS (ascending axes). Datasets are
        # sampled onto this grid, so rasters in another CRS (e.g. slippy-tile
        # sources such as GEBCO, which come back in EPSG:3857) and rasters
        # with different resolutions can be combined.
        lon_grid = np.arange(xmin, xmax + dxmin, dxmin)
        lat_grid = np.arange(ymin, ymax + dxmin, dxmin)
        glon, glat = np.meshgrid(lon_grid, lat_grid)
        zz = np.full(glon.shape, np.nan)

        found = False
        for ds in reversed(bathymetry_sets):
            name = ds.get("elevation", ds.get("name"))
            zmin = ds.get("zmin", -1.0e9)
            zmax = ds.get("zmax", 1.0e9)
            try:
                da = data_catalog.get_rasterdataset(
                    name, geom=geom, zoom=(dxmin_m, "metre")
                )
                if isinstance(da, xr.Dataset):
                    da = da[list(da.data_vars)[0]]
                if "band" in da.dims:
                    da = da.squeeze("band", drop=True)
                y_vals = da.y.values
                x_vals = da.x.values
                data = da.values.astype(np.float64)
                if y_vals[0] > y_vals[-1]:
                    y_vals = y_vals[::-1]
                    data = data[::-1, :]
                if x_vals[0] > x_vals[-1]:
                    x_vals = x_vals[::-1]
                    data = data[:, ::-1]

                # Transform the target grid into the raster's CRS
                raster_crs = None
                try:
                    raster_crs = da.raster.crs
                except AttributeError:
                    raster_crs = da.rio.crs
                sample_x, sample_y = glon.ravel(), glat.ravel()
                if raster_crs is not None and CRS(raster_crs) != CRS(self.model.crs):
                    transformer = Transformer.from_crs(
                        self.model.crs, raster_crs, always_xy=True
                    )
                    sample_x, sample_y = transformer.transform(sample_x, sample_y)

                interp = RegularGridInterpolator(
                    (y_vals, x_vals),
                    data,
                    method="linear",
                    bounds_error=False,
                    fill_value=np.nan,
                )
                vals = interp(np.column_stack([sample_y, sample_x])).reshape(
                    glon.shape
                )
                vals[(vals < zmin) | (vals > zmax)] = np.nan
                mask = np.isnan(zz)
                zz[mask] = vals[mask]
                found = True
            except Exception as exc:
                print(
                    f"get_bathymetry: reading {name!r} failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                continue

        if not found or np.all(np.isnan(zz)):
            print(
                "WARNING: no bathymetry data available for this area - "
                "refinement will have no effect."
            )

        return xr.DataArray(
            zz, coords={"lat": lat_grid, "lon": lon_grid}, dims=["lat", "lon"]
        )

    def set_bathymetry(
        self,
        bathymetry_sets: list,
        data_catalog,
        quiet: bool = True,
    ) -> None:
        """Interpolate bathymetry onto mesh nodes and store as a node variable.

        Parameters
        ----------
        bathymetry_sets : list
            List of bathymetry dataset descriptors.
        data_catalog : DataCatalog
            HydroMT data catalog used to resolve ``bathymetry_sets`` entries.
        quiet : bool, optional
            Suppress progress messages when ``True`` (default).
        """
        from scipy.interpolate import RegularGridInterpolator

        if not quiet:
            print("Getting bathymetry data ...")

        xx = self.data.obj.mesh2d_node_x
        yy = self.data.obj.mesh2d_node_y
        dxmin = self.dx / 2

        geom = gpd.GeoDataFrame(
            geometry=[
                box(
                    float(xx.min()) - dxmin,
                    float(yy.min()) - dxmin,
                    float(xx.max()) + dxmin,
                    float(yy.max()) + dxmin,
                )
            ],
            crs=self.model.crs,
        )
        dxmin_m = dxmin * 111111.0 if self.data.grid.crs.is_geographic else dxmin
        zz = np.full(len(xx), np.nan)
        for ds in reversed(bathymetry_sets):
            name = ds.get("elevation", ds.get("name"))
            zmin = ds.get("zmin", -1.0e9)
            zmax = ds.get("zmax", 1.0e9)
            try:
                da = data_catalog.get_rasterdataset(
                    name, geom=geom, zoom=(dxmin_m, "metre")
                )
                y_vals = da.y.values
                x_vals = da.x.values
                data = da.values
                if y_vals[0] > y_vals[-1]:
                    y_vals = y_vals[::-1]
                    data = data[::-1, :]
                if x_vals[0] > x_vals[-1]:
                    x_vals = x_vals[::-1]
                    data = data[:, ::-1]

                # Reproject mesh node coordinates to the raster's CRS before
                # sampling.
                raster_crs = da.raster.crs
                sample_x = xx.values
                sample_y = yy.values
                if raster_crs is not None and raster_crs != self.model.crs:
                    transformer = Transformer.from_crs(
                        self.model.crs, raster_crs, always_xy=True
                    )
                    sample_x, sample_y = transformer.transform(sample_x, sample_y)

                interp = RegularGridInterpolator(
                    (y_vals, x_vals),
                    data,
                    method="linear",
                    bounds_error=False,
                    fill_value=np.nan,
                )
                vals = interp(np.column_stack([sample_y, sample_x]))
                vals[(vals < zmin) | (vals > zmax)] = np.nan
                mask = np.isnan(zz)
                zz[mask] = vals[mask]
            except Exception as exc:
                print(
                    f"set_bathymetry: sampling {name!r} failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                continue

        ugrid2d = self.data.grid
        self.data["mesh2d_node_z"] = xu.UgridDataArray(
            xr.DataArray(data=zz, dims=[ugrid2d.node_dimension]), ugrid2d
        )
        self._elevation_overlay.invalidate()

    def refine(self, bathymetry_list, data_catalog=None) -> None:
        """Apply configured refinement strategies to the mesh.

        Parameters
        ----------
        bathymetry_list : list or None
            Bathymetry dataset descriptors for depth-based refinement.
        data_catalog : DataCatalog, optional
            HydroMT data catalog used to resolve ``bathymetry_list`` entries.
        """
        if self.refinement_depth:
            self.refine_depth(bathymetry_list, data_catalog=data_catalog)
        if self.refinement_polygon:
            self.refine_polygon()

    def refine_polygon(self, gdf: Optional[gpd.GeoDataFrame] = None) -> None:
        """Refine the mesh inside one or more polygons.

        Parameters
        ----------
        gdf : gpd.GeoDataFrame, optional
            Polygon GeoDataFrame with an optional ``"min_edge_size"`` column.
            Defaults to ``self.refinement_polygon``.
        """
        from meshkernel import GeometryList, MeshRefinementParameters

        if gdf is None:
            gdf = self.refinement_polygon

        for i, geom in enumerate(gdf.geometry):
            x, y = np.array(geom.exterior.xy)
            geometry_list = GeometryList(x, y)
            min_edge_size = (
                gdf.loc[i, "min_edge_size"]
                if "min_edge_size" in gdf.columns
                else self.min_edge_size
            )
            mrp = MeshRefinementParameters(
                min_edge_size=min_edge_size, connect_hanging_nodes=False
            )
            self.mk.mesh2d_refine_based_on_polygon(
                polygon=geometry_list, mesh_refinement_params=mrp
            )
        self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)
        self.get_datashader_dataframe()

    def refine_depth(self, bathymetry_list, data_catalog=None) -> None:
        """Refine the mesh based on bathymetric depth gradients.

        Parameters
        ----------
        bathymetry_list : list
            Bathymetry dataset descriptors.
        data_catalog : DataCatalog, optional
            HydroMT data catalog used to resolve ``bathymetry_list`` entries.
        """
        if bathymetry_list:
            self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)
            if self.data.grid.crs.is_geographic:
                dxmin = self.min_edge_size / 111111.0
            else:
                dxmin = self.min_edge_size
            bathy = self.get_bathymetry(
                bathymetry_list,
                data_catalog=data_catalog,
                dxmin=dxmin,
            )
            dfmt.refine_basegrid(
                mk=self.mk,
                data_bathy_sel=bathy,
                min_edge_size=self.min_edge_size,
                connect_hanging_nodes=False,
            )
            self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)
        else:
            print("Please select bathymetry first ...")
        self.get_datashader_dataframe()

    def refine_polygon_depth(
        self,
        bathymetry_list,
        data_catalog=None,
        gdf: Optional[gpd.GeoDataFrame] = None,
    ) -> None:
        """Refine the mesh inside polygons using bathymetric samples.

        Parameters
        ----------
        bathymetry_list : list
            Bathymetry dataset descriptors.
        data_catalog : DataCatalog, optional
            HydroMT data catalog used to resolve ``bathymetry_list`` entries.
        gdf : gpd.GeoDataFrame, optional
            Polygon GeoDataFrame with a ``"min_edge_size"`` column.  Defaults
            to ``self.refinement_polygon``.
        """
        from meshkernel import GriddedSamples, MeshRefinementParameters

        if gdf is None:
            gdf = self.refinement_polygon

        if bathymetry_list:
            self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)

            for _, row in gdf.iterrows():
                geom = row.geometry
                min_edge_size = row.min_edge_size

                if self.data.grid.crs.is_geographic:
                    dxmin = min_edge_size / 111111.0
                else:
                    dxmin = min_edge_size
                bathy = self.get_bathymetry(
                    bathymetry_list,
                    data_catalog=data_catalog,
                    dxmin=dxmin,
                )

                bounds = geom.bounds
                bathy = bathy.sortby("lat").sortby("lon")
                bathy_clip = bathy.sel(
                    lon=slice(bounds[0], bounds[2]), lat=slice(bounds[1], bounds[3])
                )

                clipped = (
                    bathy_clip.rio.write_crs(self.model.crs)
                    .rio.set_spatial_dims(x_dim="lon", y_dim="lat")
                    .rio.clip([geom], crs=self.model.crs)
                    .where(lambda x: x != 0)
                )

                gridded_samples = GriddedSamples(
                    x_coordinates=clipped.lon.to_numpy(),
                    y_coordinates=clipped.lat.to_numpy(),
                    values=clipped.to_numpy().flatten(),
                )

                mrp = MeshRefinementParameters(
                    min_edge_size=min_edge_size,
                    connect_hanging_nodes=False,
                    refinement_type=1,
                )

                try:
                    self.mk.mesh2d_refine_based_on_gridded_samples(
                        gridded_samples=gridded_samples,
                        mesh_refinement_params=mrp,
                    )
                except Exception:
                    print("Refinement failed. Please check the minimum edge size.")
                    continue

                self.data = dfmt.meshkernel_to_UgridDataset(
                    mk=self.mk, crs=self.model.crs
                )
        else:
            print("Please select bathymetry first ...")

        self.get_datashader_dataframe()

    def connect_nodes(self, bathymetry_list, data_catalog=None) -> None:
        """Connect hanging nodes in the mesh as a refinement work-around.

        Parameters
        ----------
        bathymetry_list : list
            Bathymetry dataset descriptors.
        data_catalog : DataCatalog, optional
            HydroMT data catalog used to resolve ``bathymetry_list`` entries.
        """
        if bathymetry_list:
            self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)
            dxmintmp = np.abs(self.lon_max - self.lon_min) / 3
            bathy = self.get_bathymetry(
                bathymetry_list,
                data_catalog=data_catalog,
                dxmin=dxmintmp,
            )
            dfmt.refine_basegrid(
                mk=self.mk,
                data_bathy_sel=bathy,
                min_edge_size=1000000,
                connect_hanging_nodes=True,
            )
            dfmt.meshkernel_get_illegalcells(mk=self.mk)
            self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)
            ortho = self.mk.mesh2d_get_orthogonality()
            if ortho.values.max() > 0.02:
                print(
                    f"Warning: mesh has non-orthogonal cells, max orthogonality = {ortho.values.max()}"
                )
        else:
            print("Please select bathymetry first ...")

        self.get_datashader_dataframe()

    def delete_cells(
        self,
        delete_withcoastlines: bool = False,
        delete_withpolygon=None,
    ) -> None:
        """Delete mesh cells overlapping land or a given polygon.

        Parameters
        ----------
        delete_withcoastlines : bool, optional
            Remove cells on land using GSHHG coastlines (default ``False``).
        delete_withpolygon : gpd.GeoDataFrame, optional
            GeoDataFrame of polygons whose interior cells should be deleted.
        """
        if delete_withcoastlines:
            dfmt.meshkernel_delete_withcoastlines(mk=self.mk, res="h")
        if delete_withpolygon is not None:
            dfmt.meshkernel_delete_withgdf(
                mk=self.mk, coastlines_gdf=delete_withpolygon
            )
        dfmt.meshkernel_get_illegalcells(mk=self.mk)
        self.data = dfmt.meshkernel_to_UgridDataset(mk=self.mk, crs=self.model.crs)
        self.get_datashader_dataframe()

    def snap_to_grid(
        self, polyline: gpd.GeoDataFrame, max_snap_distance: float = 1.0
    ) -> gpd.GeoDataFrame:
        """Snap a polyline GeoDataFrame to the nearest grid edges.

        Parameters
        ----------
        polyline : gpd.GeoDataFrame
            Input LineString GeoDataFrame to snap.
        max_snap_distance : float, optional
            Maximum snapping distance (default ``1.0``).

        Returns
        -------
        gpd.GeoDataFrame
            Snapped polyline GeoDataFrame, or an empty GeoDataFrame if the
            input is empty.
        """
        if len(polyline) == 0:
            return gpd.GeoDataFrame()
        geom_list = []
        for iline, line in polyline.iterrows():
            geom = line["geometry"]
            if geom.geom_type == "LineString":
                geom_list.append(geom)
        gdf = gpd.GeoDataFrame({"geometry": geom_list})
        print("Snapping to grid ...")
        snapped_uds, snapped_gdf = xu.snap_to_grid(
            gdf, self.data.grid, max_snap_distance=max_snap_distance
        )
        print("Snapping to grid done.")
        snapped_gdf = snapped_gdf.set_crs(self.model.crs)
        return snapped_gdf

    def face_coordinates(self) -> tuple:
        """Return x and y coordinates of mesh face centres.

        Returns
        -------
        x : np.ndarray
            X-coordinates of face centres.
        y : np.ndarray
            Y-coordinates of face centres.
        """
        xy = self.data.grid.face_coordinates
        return xy[:, 0], xy[:, 1]

    def get_exterior(self) -> None:
        """Compute the exterior polygon(s) of the mesh and store in ``self.exterior``."""
        try:
            indx = self.data.grid.edge_node_connectivity[
                self.data.grid.exterior_edges, :
            ]
            x = self.data.grid.node_x[indx]
            y = self.data.grid.node_y[indx]
            linestrings = [
                shapely.LineString(np.column_stack((x[i], y[i]))) for i in range(len(x))
            ]
            merged = shapely.ops.linemerge(linestrings)
            polygons = shapely.ops.polygonize(merged)
            self.exterior = gpd.GeoDataFrame(
                geometry=list(polygons), crs=self.model.crs
            )
        except Exception:
            self.exterior = gpd.GeoDataFrame()

    def bounds(self, crs=None, buffer: float = 0.0) -> list:
        """Return the bounding box of the grid exterior.

        Parameters
        ----------
        crs : object, optional
            Target CRS for the returned bounds.  Defaults to the model CRS.
        buffer : float, optional
            Fractional buffer applied to each side (default ``0.0``).

        Returns
        -------
        list of float
            ``[lon_min, lat_min, lon_max, lat_max]`` in the requested CRS.
        """
        if crs is None:
            crs = self.model.crs
        # The exterior is only computed when a grid is read; compute it on
        # demand for grids that were built or modified in memory.
        if getattr(self, "exterior", None) is None or self.exterior.empty:
            self.get_exterior()
        lst = self.exterior.to_crs(crs=crs).total_bounds.tolist()
        dx = lst[2] - lst[0]
        dy = lst[3] - lst[1]
        lst[0] = lst[0] - buffer * dx
        lst[1] = lst[1] - buffer * dy
        lst[2] = lst[2] + buffer * dx
        lst[3] = lst[3] + buffer * dy
        return lst

    def get_datashader_dataframe(self) -> None:
        """Invalidate cached edge/elevation overlays so they rebuild on next render."""
        self._mesh_overlay.invalidate()
        self._elevation_overlay.invalidate()

    def map_overlay(
        self,
        file_name,
        xlim=None,
        ylim=None,
        color: str = "black",
        width: int = 800,
        **kwargs,
    ) -> bool:
        """Render a PNG map overlay of the mesh edges.

        One-line wrapper around :class:`cht_delft3dfm.map_overlay.MeshOverlay`.
        """
        if self.data is None:
            return False
        return self._mesh_overlay.render(
            ugrid=self.data.grid,
            source_crs=self.model.crs,
            file_name=file_name,
            xlim=xlim,
            ylim=ylim,
            color=color,
            width=width,
        )


def inpolygon(xq: np.ndarray, yq: np.ndarray, p) -> np.ndarray:
    """Test whether query points lie inside a polygon.

    Parameters
    ----------
    xq : np.ndarray
        X-coordinates of query points.
    yq : np.ndarray
        Y-coordinates of query points.
    p : shapely.geometry.Polygon
        Polygon to test against.

    Returns
    -------
    np.ndarray of bool
        Boolean array with the same shape as *xq*, ``True`` where the
        corresponding point is inside *p*.
    """
    shape = xq.shape
    xq = xq.reshape(-1)
    yq = yq.reshape(-1)
    q = [(xq[i], yq[i]) for i in range(xq.shape[0])]
    p = path.Path([(crds[0], crds[1]) for i, crds in enumerate(p.exterior.coords)])
    return p.contains_points(q).reshape(shape)


def binary_search(val_array: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Find indices of *vals* inside a sorted array using binary search.

    Parameters
    ----------
    val_array : np.ndarray
        Sorted 1-D reference array.
    vals : np.ndarray
        Values to look up.

    Returns
    -------
    np.ndarray of int
        Array of indices into *val_array* where each value of *vals* was found,
        or ``-1`` if not found.
    """
    indx = np.searchsorted(val_array, vals)
    not_ok = np.where(indx == len(val_array))[0]
    indx[np.where(indx == len(val_array))[0]] = 0
    is_ok = np.where(val_array[indx] == vals)[0]
    indices = np.zeros(len(vals), dtype=int) - 1
    indices[is_ok] = indx[is_ok]
    indices[not_ok] = -1
    return indices


def gdf2list(gdf_in: gpd.GeoDataFrame) -> list:
    """Split a GeoDataFrame into a list of single-row GeoDataFrames.

    Parameters
    ----------
    gdf_in : gpd.GeoDataFrame
        Input GeoDataFrame with one or more rows.

    Returns
    -------
    list of gpd.GeoDataFrame
        One GeoDataFrame per feature.
    """
    gdf_out = []
    for feature in gdf_in.iterfeatures():
        gdf_out.append(gpd.GeoDataFrame.from_features([feature]))
    return gdf_out
