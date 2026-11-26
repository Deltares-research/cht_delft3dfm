"""Delft3D-FM boundary conditions: generate, load, write, and set forcing time series."""

import os
from pathlib import Path
from typing import Optional

# from pandas.tseries.offsets import DateOffset
import dfm_tools as dfmt
import geopandas as gpd
import hydrolib.core.dflowfm as hcdfm
import numpy as np
import pandas as pd
from cht_utils.fileio.pli_file import gdf2pli, pli2gdf
from hydrolib.core.base.file_manager import ResolveRelativeMode, file_load_context

G = 9.81
# Depth (m) used instead of shallower depths in the Riemann conversion (as in the
# Delft3D-FLOW model maker), so that dry or very shallow points do not blow up
RIEMANN_MINIMUM_DEPTH = 1.0
# Boundary types supported by the model maker, and their quantity in the .ext/.bc files
BOUNDARY_QUANTITIES = {"waterlevel": "waterlevelbnd", "riemann": "riemannbnd"}


def _phasor(amplitude: float, phase: float) -> complex:
    """Complex amplitude of a tidal component (NaN, e.g. on land, becomes 0)."""
    if not (np.isfinite(amplitude) and np.isfinite(phase)):
        return 0j
    return amplitude * np.exp(1j * np.deg2rad(phase))


def riemann_astro(
    z: pd.DataFrame,
    u: pd.DataFrame,
    v: pd.DataFrame,
    normal: tuple,
    depth: float,
) -> pd.DataFrame:
    """Astronomic components of a D-Flow FM Riemann boundary (``riemannbnd``).

    D-Flow FM imposes ``u + sqrt(g/h) zeta = sqrt(g/h) (2 zeta_b - zeta_0)`` at a
    Riemann boundary (``s1nod.f90``), with ``u`` the velocity into the model,
    ``zeta_0`` the initial water level and ``zeta_b`` the value in the .bc file.
    For a tide with water level ``zeta`` and velocity ``u_n`` (into the model) this
    gives ``zeta_b = zeta_0 + (zeta - zeta_0 + u_n sqrt(h/g)) / 2``: each tidal
    constituent is the half of the combined phasor, and A0 is kept as is (assuming
    the initial water level equals the mean level).

    Parameters
    ----------
    z : pd.DataFrame
        Water level constituents (index constituent; columns ``amplitude`` in m and
        ``phase`` in degrees).
    u, v : pd.DataFrame
        Eastward and northward velocity constituents (m/s), same layout. NaN
        (no data, e.g. land) counts as zero.
    normal : tuple of float
        Unit vector (east, north) pointing into the model.
    depth : float
        Still water depth (m, positive down) at the point.

    Returns
    -------
    pd.DataFrame
        Constituents of ``zeta_b`` (``amplitude`` in m, ``phase`` in degrees).
    """
    h = max(float(depth), RIEMANN_MINIMUM_DEPTH) if np.isfinite(depth) else RIEMANN_MINIMUM_DEPTH
    factor = np.sqrt(h / G)
    nx, ny = normal
    amplitude = []
    phase = []
    for constituent, row in z.iterrows():
        if str(constituent).upper() == "A0":
            amplitude.append(row["amplitude"])
            phase.append(row["phase"])
            continue
        un = 0j
        for df, n in ((u, nx), (v, ny)):
            if constituent in df.index:
                un += n * _phasor(df.loc[constituent, "amplitude"], df.loc[constituent, "phase"])
        r = 0.5 * (_phasor(row["amplitude"], row["phase"]) + factor * un)
        amplitude.append(abs(r))
        phase.append(np.mod(np.rad2deg(np.angle(r)), 360.0))
    return pd.DataFrame({"amplitude": amplitude, "phase": phase}, index=z.index)


class Delft3DFMBoundaryConditions:
    """Boundary condition manager for Delft3D-FM models.

    Parameters
    ----------
    model : Delft3DFM
        Parent model instance.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.forcing = "timeseries"
        self.gdf = gpd.GeoDataFrame()
        self.times = []
        self.bcafile = "waterlevel_astro.bc"
        self.gdf_points = gpd.GeoDataFrame()  # Contains the tide points
        self.bzsfile = "waterlevel_timeseries.bc"
        # "waterlevel" (waterlevelbnd) or "riemann" (riemannbnd)
        self.boundary_type = "waterlevel"

    @property
    def quantity(self) -> str:
        """Quantity of the boundary in the .ext and .bc files."""
        return BOUNDARY_QUANTITIES[self.boundary_type]

    def set_boundary_type(self, boundary_type: str) -> None:
        """Set the boundary type and the matching astronomic file name.

        Parameters
        ----------
        boundary_type : str
            ``"waterlevel"`` (``waterlevel_astro.bc``) or ``"riemann"``
            (``riemann_astro.bc``).
        """
        if boundary_type not in BOUNDARY_QUANTITIES:
            raise ValueError(
                f"Unknown boundary type '{boundary_type}'; use one of "
                f"{list(BOUNDARY_QUANTITIES)}"
            )
        self.boundary_type = boundary_type
        self.bcafile = f"{boundary_type}_astro.bc"

    def _point_lines(self) -> list:
        """Coordinates of each boundary line part, in the order of ``gdf_points``."""
        parts = []
        for geom in self.gdf.geometry:
            if geom.geom_type == "LineString":
                parts.append(np.asarray(geom.coords)[:, :2])
            elif geom.geom_type == "MultiLineString":
                parts += [np.asarray(p.coords)[:, :2] for p in geom.geoms]
        return parts

    def inward_normals(self) -> np.ndarray:
        """Unit normal (east, north) pointing into the model at every boundary point.

        The normal is perpendicular to the boundary line (central differences along
        each line part). It points to the side of the nearest mesh face centre.
        In geographic coordinates the longitude differences are scaled with
        cos(latitude), so that the normal is in true east/north components.

        Returns
        -------
        np.ndarray
            Array of shape (number of points, 2).
        """
        from scipy.spatial import cKDTree

        geographic = self.model.crs is not None and self.model.crs.is_geographic
        xf, yf = self.model.grid.data.grid.face_coordinates.T
        tree = cKDTree(np.c_[xf, yf])
        normals = []
        for xy in self._point_lines():
            n = len(xy)
            if n < 2:
                normals += [np.array([np.nan, np.nan])] * n
                continue
            tangent = np.gradient(xy, axis=0)
            scale = np.cos(np.deg2rad(xy[:, 1])) if geographic else np.ones(n)
            tx, ty = tangent[:, 0] * scale, tangent[:, 1]
            nrm = np.c_[-ty, tx]
            nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-30)[:, None]
            _, iface = tree.query(xy)
            to_face = np.c_[(xf[iface] - xy[:, 0]) * scale, yf[iface] - xy[:, 1]]
            flip = np.sum(nrm * to_face, axis=1) < 0.0
            nrm[flip] *= -1.0
            normals += list(nrm)
        return np.array(normals).reshape(-1, 2)

    def depth_at_points(self) -> np.ndarray:
        """Still water depth (m, positive down) at the boundary points (nearest mesh node).

        Raises
        ------
        ValueError
            If the mesh has no bed levels (``mesh2d_node_z``).
        """
        from scipy.spatial import cKDTree

        data = self.model.grid.data
        if data is None or "mesh2d_node_z" not in data:
            raise ValueError("The mesh has no bathymetry; generate the bathymetry first.")
        grid = data.grid
        tree = cKDTree(np.c_[grid.node_x, grid.node_y])
        xy = np.c_[self.gdf_points.geometry.x, self.gdf_points.geometry.y]
        _, inode = tree.query(xy)
        return -np.asarray(data["mesh2d_node_z"].values)[inode]

    def set_riemann_astro(self, velocity_u: list, velocity_v: list) -> list:
        """Turn the water level constituents in ``gdf_points["astro"]`` into Riemann ones.

        Parameters
        ----------
        velocity_u, velocity_v : list of pd.DataFrame
            Eastward and northward velocity constituents (m/s) at every boundary
            point, in the order of ``gdf_points``.

        Returns
        -------
        list of str
            Names of the points without velocity data (all NaN, e.g. on land);
            their velocity is taken as zero.
        """
        normals = self.inward_normals()
        depths = self.depth_at_points()
        missing = []
        astro = []
        for ip, (_, point) in enumerate(self.gdf_points.iterrows()):
            u, v = velocity_u[ip], velocity_v[ip]
            if u["amplitude"].isna().all() and v["amplitude"].isna().all():
                missing.append(point["name"])
            normal = normals[ip]
            if not np.all(np.isfinite(normal)):
                normal = (0.0, 0.0)
            astro.append(riemann_astro(point["astro"], u, v, normal, depths[ip]))
        for index, df in zip(self.gdf_points.index, astro):
            self.gdf_points.at[index, "astro"] = df  # noqa: PD008
        self.set_boundary_type("riemann")
        return missing

    def generate_bnd(
        self,
        bnd_withcoastlines: bool = False,
        bnd_withpolygon=None,
        resolution: float = 0.06,
    ) -> None:
        """Generate the open boundary polyline from the mesh.

        Parameters
        ----------
        bnd_withcoastlines : bool, optional
            Remove land sections using GSHHG coastlines (default ``False``).
        bnd_withpolygon : gpd.GeoDataFrame, optional
            Polygon GeoDataFrame used to clip the boundary to a specific area.
        resolution : float, optional
            Interpolation resolution along the boundary in degrees (default
            ``0.06``).
        """
        from shapely import LineString, MultiLineString, MultiPolygon
        from shapely.ops import linemerge

        if not self.model.grid.mk:
            print('"First generate the grid')
            return

        if bnd_withcoastlines:
            bnd_gdf = dfmt.generate_bndpli_cutland(
                mk=self.model.grid.mk, res="h", buffer=0.01
            )
        if bnd_withpolygon is not None:
            mesh_bnds = self.model.grid.mk.mesh2d_get_mesh_boundaries_as_polygons()
            if mesh_bnds.geometry_separator in mesh_bnds.x_coordinates:
                raise Exception("use dfmt.generate_bndpli_cutland() on an uncut grid")
            mesh_bnds_xy = np.c_[mesh_bnds.x_coordinates, mesh_bnds.y_coordinates]
            pol_gdf = bnd_withpolygon

            meshbnd_ls = LineString(mesh_bnds_xy)
            pol_mp = MultiPolygon(pol_gdf.geometry.tolist())
            bnd_ls = meshbnd_ls.intersection(pol_mp)

            if isinstance(bnd_ls, MultiLineString):
                print(
                    "attemting to merge lines in MultiLineString to single LineString (if connected)"
                )
                bnd_ls = linemerge(bnd_ls)

            names = pol_gdf.get("name", [None])
            if isinstance(bnd_ls, MultiLineString):
                geoms = list(bnd_ls.geoms)
                names = (list(names) * len(geoms))[: len(geoms)]
                bnd_gdf = gpd.GeoDataFrame({"geometry": geoms, "name": names})
            else:
                bnd_gdf = gpd.GeoDataFrame({"geometry": [bnd_ls], "name": [names[0]]})
            bnd_gdf.crs = pol_gdf.crs

        self.gdf = dfmt.interpolate_bndpli(bnd_gdf, res=resolution)
        self.gdf_points = mline2point(self.gdf)

    def write_bnd(self, file_name: Optional[str] = None) -> None:
        """Write the boundary polyline to a PLI file.

        Parameters
        ----------
        file_name : str, optional
            Output file path.  Defaults to ``<model.path>/bnd.pli``.
        """
        if not file_name:
            file_name = os.path.join(self.model.path, "bnd.pli")
        gdf2pli(self.gdf, file_name, add_point_name=True)

    def load_bnd(self, file_name: Optional[str] = None) -> None:
        """Load the boundary polyline from a PLI file.

        Parameters
        ----------
        file_name : str, optional
            Input file path.  Defaults to ``<model.path>/bnd.pli``.
        """
        if not file_name:
            file_name = os.path.join(self.model.path, "bnd.pli")
        self.gdf = pli2gdf(file_name)
        self.gdf.crs = self.model.crs
        self.gdf_points = mline2point(self.gdf)

    def write_boundary_conditions_astro(self) -> None:
        """Write astronomical tidal boundary conditions to the BC file.

        Does nothing if no BCA file name is set or there are no boundary
        points.
        """
        if not self.bcafile:
            return

        if len(self.gdf_points.index) == 0:
            return

        filename = os.path.join(self.model.path, self.bcafile)
        quantity = self.quantity

        with open(filename, "w") as fid:
            for ip, point in self.gdf_points.iterrows():
                astro = point["astro"]
                name = point["name"]
                fid.write("[forcing]\n")
                fid.write(f"Name                            = {name}\n")
                fid.write("Function                        = astronomic\n")
                fid.write("Quantity                        = astronomic component\n")
                fid.write("Unit                            = -\n")
                fid.write(f"Quantity                        = {quantity} amplitude\n")
                fid.write("Unit                            = m\n")
                fid.write(f"Quantity                        = {quantity} phase\n")
                fid.write("Unit                            = deg\n")
                for constituent, row in astro.iterrows():
                    fid.write(
                        f"{constituent:6s}{row['amplitude']:10.5f}{row['phase']:10.2f}\n"
                    )
                fid.write("\n")

    def write_boundary_conditions_timeseries(self) -> None:
        """Write time-series water-level boundary conditions to the BC file.

        Does nothing if no BZS file name is set or there are no boundary
        points.
        """
        if not self.bzsfile:
            return

        if len(self.gdf_points.index) == 0:
            return

        filename = os.path.join(self.model.path, self.bzsfile)

        tref = pd.to_datetime(str(self.model.input.time.refdate), format="%Y%m%d")
        tref_str = tref.strftime("%Y-%m-%d")

        with open(filename, "w") as fid:
            for ip, point in self.gdf_points.iterrows():
                timeseries = point["timeseries"]
                name = point["name"]

                if timeseries is None or timeseries.empty:
                    continue

                fid.write("[forcing]\n")
                fid.write(f"Name                            = {name}\n")
                fid.write("Function                        = timeseries\n")
                fid.write("Time-interpolation              = linear\n")
                fid.write("Quantity                        = time\n")
                fid.write(f"Unit                            = minutes since {tref_str}\n")
                fid.write("Quantity                        = waterlevelbnd\n")
                fid.write("Unit                            = m\n")

                for timestamp, row in timeseries.iterrows():
                    minutes_since_ref = (timestamp - tref).total_seconds() / 60.0
                    fid.write(f"{minutes_since_ref:10.2f}{row['wl']:10.2f}\n")

                fid.write("\n")

    def write_ext_wl(
        self,
        poly_file: Optional[str] = None,
        ext_file_new: Optional[str] = None,
        forcingtype: str = "bca",
    ) -> None:
        """Write a water-level boundary entry to the new-style external forcing file.

        Parameters
        ----------
        poly_file : str, optional
            Path to the PLI boundary file.  Defaults to
            ``<model.path>/bnd.pli``.
        ext_file_new : str, optional
            Path to the external forcing file.  Defaults to
            ``<model.path>/bnd_new.ext``.
        forcingtype : str, optional
            ``"bca"`` for astronomical forcing or ``"bzs"`` for time-series
            forcing (default ``"bca"``).
        """
        if not poly_file:
            poly_file = os.path.join(self.model.path, "bnd.pli")

        if not ext_file_new:
            ext_file_new = os.path.join(self.model.path, "bnd_new.ext")

        if forcingtype == "bca":
            forcingfile = self.bcafile
            # Water level or Riemann, depending on the boundary type
            quantity = self.quantity
        elif forcingtype == "bzs":
            forcingfile = self.bzsfile
            quantity = "waterlevelbnd"

        if not self.model.input.external_forcing.extforcefilenew:
            self.model.input.external_forcing.extforcefilenew = hcdfm.ExtModel()
            self.model.input.external_forcing.extforcefilenew.filepath = Path(
                ext_file_new
            )

        # Replace an earlier boundary on the same polyline (e.g. generated before,
        # or with another type), rather than adding a second one
        ext = self.model.input.external_forcing.extforcefilenew
        ext.boundary = [
            b
            for b in ext.boundary
            if _file_name(b.locationfile) != os.path.basename(str(poly_file))
        ]

        # D-Flow FM reads the files in the .ext file relative to the .ext file, so
        # write relative paths (the model can then be moved or run elsewhere).
        # hydrolib checks the files on construction; resolve them against the
        # .ext folder rather than the working directory.
        ext_dir = os.path.dirname(os.path.abspath(str(ext_file_new)))
        forcing_path = os.path.join(self.model.path, forcingfile)
        with file_load_context() as context:
            context.push_new_parent(Path(ext_dir), ResolveRelativeMode.ToParent)
            boundary_object = hcdfm.Boundary(
                quantity=quantity,
                locationfile=_relative_path(poly_file, ext_dir),
                forcingfile=_relative_path(forcing_path, ext_dir),
            )
        ext.boundary.append(boundary_object)

        self.model.input.external_forcing.extforcefilenew.save(
            filepath=ext_file_new, path_style="windows"
        )

    def set_timeseries(
        self,
        shape: str = "constant",
        timestep: float = 600.0,
        offset: float = 0.0,
        amplitude: float = 1.0,
        phase: float = 0.0,
        period: float = 43200.0,
        peak: float = 1.0,
        tpeak: float = 86400.0,
        duration: float = 43200.0,
    ) -> None:
        """Generate synthetic water-level time series for all boundary points.

        Parameters
        ----------
        shape : str, optional
            Waveform shape: ``"constant"``, ``"sine"``, or ``"gaussian"``
            (default ``"constant"``).
        timestep : float, optional
            Time step in seconds (default ``600.0``).
        offset : float, optional
            Constant water-level offset in metres (default ``0.0``).
        amplitude : float, optional
            Wave amplitude in metres for the sine shape (default ``1.0``).
        phase : float, optional
            Phase offset in degrees for the sine shape (default ``0.0``).
        period : float, optional
            Wave period in seconds for the sine shape (default ``43200.0``).
        peak : float, optional
            Peak height in metres for the Gaussian shape (default ``1.0``).
        tpeak : float, optional
            Time of peak in seconds since the start for the Gaussian shape
            (default ``86400.0``).
        duration : float, optional
            Characteristic duration in seconds for the Gaussian shape
            (default ``43200.0``).
        """
        tref = pd.to_datetime(str(self.model.input.time.refdate), format="%Y%m%d")

        if self.model.input.time.startdatetime:
            t_start = pd.to_datetime(
                str(self.model.input.time.startdatetime), format="%Y%m%d%H%M%S"
            )
            t_stop = pd.to_datetime(
                str(self.model.input.time.stopdatetime), format="%Y%m%d%H%M%S"
            )
        else:
            tunit = self.model.input.time.tunit.upper()
            unit_map = {"S": "seconds", "M": "minutes", "H": "hours", "D": "days"}
            tdelta_unit = unit_map.get(tunit, "seconds")
            t_start = tref + pd.to_timedelta(
                self.model.input.time.tstart, unit=tdelta_unit
            )
            t_stop = tref + pd.to_timedelta(
                self.model.input.time.tstop, unit=tdelta_unit
            )

        t0 = (t_start - tref).total_seconds()
        t1 = (t_stop - tref).total_seconds()
        dt = t1 - t0 if shape == "constant" else timestep
        time = np.arange(t0, t1 + dt, dt)

        nt = len(time)
        if shape == "constant":
            wl = [offset] * nt
        elif shape == "sine":
            wl = offset + amplitude * np.sin(
                2 * np.pi * time / period + phase * np.pi / 180
            )
        elif shape == "gaussian":
            wl = offset + peak * np.exp(-(((time - tpeak) / (0.25 * duration)) ** 2))
        elif shape == "astronomical":
            return

        times = pd.date_range(
            start=t_start, end=t_stop, freq=pd.tseries.offsets.DateOffset(seconds=dt)
        )

        if "timeseries" not in self.gdf_points.columns:
            self.gdf_points["timeseries"] = None
        self.gdf_points["timeseries"] = self.gdf_points["timeseries"].astype(object)
        df = pd.DataFrame({"wl": wl}, index=times)
        self.gdf_points["timeseries"] = [df.copy() for _ in range(len(self.gdf_points))]


def _relative_path(path: str, start: str) -> str:
    """*path* relative to *start* (forward slashes), or absolute on another drive."""
    try:
        return os.path.relpath(os.path.abspath(str(path)), start).replace("\\", "/")
    except ValueError:
        return os.path.abspath(str(path))


def _file_name(file_model) -> str:
    """Base name of a hydrolib file reference (file model, path or string)."""
    path = getattr(file_model, "filepath", file_model)
    return os.path.basename(str(path)) if path else ""


def mline2point(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Explode (Multi)LineString geometries to individual Point features.

    Each vertex of every LineString is assigned a name derived from the parent
    row's ``"name"`` column and a zero-padded sequence number.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Input GeoDataFrame containing LineString or MultiLineString geometries.

    Returns
    -------
    gpd.GeoDataFrame
        New GeoDataFrame where every row is a single Point.
    """
    from shapely.geometry import Point

    point_records = []

    for idx, row in gdf.iterrows():
        geom = row.geometry
        base_name = row["name"]

        if geom.geom_type == "LineString":
            coords = geom.coords
        elif geom.geom_type == "MultiLineString":
            coords = []
            for part in geom.geoms:
                coords.extend(part.coords)
        else:
            continue

        for i, coord in enumerate(coords, start=1):
            new_name = f"{base_name}_{str(i).zfill(4)}"
            point_records.append({"geometry": Point(coord), "name": new_name})

    gdf_points = gpd.GeoDataFrame(point_records, crs=gdf.crs)

    return gdf_points
