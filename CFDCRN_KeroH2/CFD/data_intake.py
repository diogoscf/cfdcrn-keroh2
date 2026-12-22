from __future__ import annotations

from abc import ABC, abstractmethod
from collections import UserDict
from functools import cached_property
from typing import Final, Literal, Self, TypedDict, Unpack, cast, overload, override  # overload/override at runtime

import h5py
import numpy as np
from scipy.interpolate import griddata

from CFDCRN_KeroH2.chem import chemtools, init_gas, mechanisms
from CFDCRN_KeroH2.util import (
    cache_keepsignature,
    config,
    constants,
    freezekeydefaultdict,
    logtools,
    profile_keepsignature,
    serializing,
    vectors,
)

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from pathlib import Path

    import cantera as ct

    from CFDCRN_KeroH2.util.types import Float1DArr, Float2DArr, GridDataKwargs, Int1DArr, IntType

    class CFDDataInit_Kwargs(TypedDict, total=False):
        default_block: str
        loglevel: int | None
        mechanism_for_gas: str

    type AvailableCFDModels = Literal["SBES", "RANS"]

    type FlowSolIntegralOperations = Literal["sum", "mean", "max", "min", "weighted_avg", "gasmass_avg", "liqmass_avg"]


def cfd_path(*path_parts: str | Path) -> Path:
    """
    Get the path to a file in the CFD data directory.

    Parameters
    ---------
    *path_parts: str or pathlib.Path
        The parts of the path to the file, relative to the CFD data directory.
        For example, if the file is at `data/CFD/RANS/file.cgns`, then `path_parts` should be `"RANS", "file.cgns"`.

    Returns
    -------
    Path
        The full path to the file.
    """
    return config.CFD_DATA_DIR.joinpath(*path_parts)


filenames = {  # organised by model (RANS/SBES) and HPS
    "SBES": {
        "0.00": "SBES_HPS00_avgd_AAI20_ADIABATIC_CONVERTED.cgns",
        "0.60": "SBES_HPS06_avgd_AAI20_ADIABATIC_CONVERTED.cgns",
        "1.00": "SBES_HPS10_avgd_AAI20_ADIABATIC_CONVERTED.cgns",
    },
    "RANS": {
        "0.00": "RANS_HPS00_AAI20_ADIABATIC_CONVERTED.cgns",
        "1.00": "RANS_HPS10_AAI20_ADIABATIC_CONVERTED.cgns",
    },
}

KEYS_ORDER = {
    "SBES": 0,
    "RANS": 1,
}

FACTOR_TO_FULL = {
    "SBES": 1,
    "RANS": 6,  # only a 60 degree slice is simulated
}


class _CalculatedDataKey(ABC):
    """
    A class to allow for a data key to be based on a calculation from one or more data keys.
    """

    def __init__(self, *keys: str | _CalculatedDataKey) -> None:
        self.keys = keys

    def get(self, flowsol_callable: Callable[[str | _CalculatedDataKey], Float1DArr]) -> Float1DArr:
        data = (flowsol_callable(k) for k in self.keys)
        return self._method(*data)

    @abstractmethod
    def _method(self, *args: Float1DArr) -> Float1DArr:
        """The method to combine the data. Must be implemented by subclasses."""
        ...


class _Prod(_CalculatedDataKey):
    """Combine data keys by multiplying them together."""

    @override
    def _method(self, *args: Float1DArr) -> Float1DArr:
        res: Float1DArr = np.prod(args, axis=0)
        return res


class _Sum(_CalculatedDataKey):
    """Combine data keys by multiplying them together."""

    @override
    def _method(self, *args: Float1DArr) -> Float1DArr:
        res: Float1DArr = np.sum(args, axis=0)
        return res


class _Inv(_CalculatedDataKey):
    """Convert a data key by taking its inverse."""

    @override
    def _method(self, *args: Float1DArr) -> Float1DArr:
        if len(args) != 1:
            raise ValueError("Inv can only be used with a single data key.")
        res: Float1DArr = 1 / args[0]
        return res


class _GaugeToAbsPressure(_CalculatedDataKey):
    """Convert a gauge pressure data key to absolute pressure."""

    @override
    def _method(self, *args: Float1DArr) -> Float1DArr:
        if len(args) != 1:
            raise ValueError("GaugeToAbsPressure can only be used with a single data key.")
        res: Float1DArr = args[0] + constants.P_0
        return res


# always as [LES_key, RANS_key]
# None means key not supported for that model
DATA_KEYS: dict[str, tuple[str | _CalculatedDataKey | None, str | _CalculatedDataKey | None]] = {
    "hrr_vol": ("mean_hrr", "heat_release_rate"),  # W/m^3
    "hrr": (_Prod("hrr_vol", "cell_volume"), _Prod("hrr_vol", "cell_volume")),  # W
    "t": ("mean_temperature", "temperature"),
    "p": (_GaugeToAbsPressure("mean_pressure"), _GaugeToAbsPressure("pressure")),
    "rho": ("mean_rho", "density"),
    "v": ("mean_velocity_magnitude", "velocity_magnitude"),
    "v_x": ("mean_x_velocity", "x_velocity"),
    "v_y": ("mean_y_velocity", "y_velocity"),
    "v_z": ("mean_z_velocity", "z_velocity"),
    "v_ax": ("mean_ax_vel", "axial_velocity"),
    "v_rad": ("mean_rad_vel", "radial_velocity"),
    "v_ang": ("mean_tan_vel", "tangential_velocity"),
    "flow_age": ("mean_residence_time", "uds_0_scalar"),
    "x_coord": ("x_coordinate", "x_coordinate"),
    "y_coord": ("y_coordinate", "y_coordinate"),
    "z_coord": ("z_coordinate", "z_coordinate"),
    "ax_coord": ("axial_coordinate", "axial_coordinate"),
    "rad_coord": ("radial_coordinate", "radial_coordinate"),
    "ang_coord": (
        "abs_angular_coordinate",
        "abs_angular_coordinate",
    ),  # there is also angular_coordinate but Paraview suggests that one is weird
    "phi": ("mean_phi", "expr:phi"),
    "cell_volume": ("cell_volume", "cell_volume"),
    "gas_mass": (_Prod("rho", "cell_volume"), _Prod("rho", "cell_volume")),  # mass of gas in cell
}

SHORTHANDS: dict[str, str] = {}

# Keys for liquid phase
DATA_KEYS |= {
    "liq_concentration": (_Prod("liq_density", "vof"), "dpm_concentration"),  # liquid mass / cell total volume
    "liq_volume": (_Prod("vof", "cell_volume"), _Prod("vof", "cell_volume")),
    "liq_density": ("mean_dpm_density", _Prod("liq_mass", _Inv("liq_volume"))),  # liquid mass / liquid volume
    "liq_mass": (_Prod("liq_concentration", "cell_volume"), _Prod("liq_concentration", "cell_volume")),
    "tot_mass": (_Sum("liq_mass", "gas_mass"), _Sum("liq_mass", "gas_mass")),
    "liq_ratio": (_Prod("liq_mass", _Inv("tot_mass")), _Prod("liq_mass", _Inv("tot_mass"))),  # liquid mass / total mass
    "t_liq": ("mean_dpm_temp", "dpm_temp"),
    "smd": ("mean_dpm_d32", "dpm_d32"),
    "n_particles": (_Prod("n_particle_density", "cell_volume"), "dpm_particles_in_cell"),
    "n_particle_density": ("mean_dpm_number_density", _Prod("n_particles", _Inv("cell_volume"))),  # N / cell volume
    "vof": ("mean_dpm_vof", "dpm_vof"),  # volume fraction of liquid in cell (liq vol / cell vol)
    "liq_x_vel": ("mean_dpm_x_vel", "dpm_x_vel"),
    "liq_y_vel": ("mean_dpm_y_vel", "dpm_y_vel"),
    "liq_z_vel": ("mean_dpm_z_vel", "dpm_z_vel"),
}

# All species in Z79 mechanism (used by CFD) - note that not all are available for all conditions
SPECIES = [
    *["C11H22", "C11H21", "C11H21O2", "C11H20OOH", "C11H20", "C11ket", "OOC11H20OOH"],
    *["C5H11CO", "C2H5", "C2H4", "C2H3", "C2H2", "C2H", "CH2", "CH", "CH4", "CH3", "CH3O"],
    *["CH2O", "HCO", "CO", "CO2", "O2", "N2", "H2O", "H", "O", "OH", "H2", "HO2", "H2O2"],
]
for sp in SPECIES:
    y_sp = f"y_{sp.lower()}"
    DATA_KEYS[y_sp] = (f"mean_{sp.lower()}_mass_fraction", sp.lower())
    SHORTHANDS[sp.lower()] = y_sp  # allow for access as Y_sp or just sp

# define shorthands
SHORTHANDS |= {
    "x": "x_coord",
    "y": "y_coord",
    "z": "z_coord",
    "vx": "v_x",
    "vy": "v_y",
    "vz": "v_z",
    "volume": "cell_volume",
    "v_x_liq": "liq_x_vel",
    "v_y_liq": "liq_y_vel",
    "v_z_liq": "liq_z_vel",
    "vx_liq": "liq_x_vel",
    "vy_liq": "liq_y_vel",
    "vz_liq": "liq_z_vel",
    "liq_conc": "liq_concentration",
}


def data_key(model: str, key: str) -> str | _CalculatedDataKey:
    """
    Get the appropriate key for a given model and data type.
    Input key is returned if model or key is not found in the mapping.

    Parameters
    ---------
    model : str
        The CFD model used (e.g. "RANS" or "SBES").
    key : str
        The data type (e.g. "V_X" or "SMD").

    Returns
    -------
    str
        The appropriate key for the given model and data type.
        Returns the input key if the model or key is not found in the mapping.
    """
    k = SHORTHANDS.get(key.lower(), key.lower())  # if not in shorthands, just get lowercase key
    if k in DATA_KEYS and model in KEYS_ORDER:
        conv_key = DATA_KEYS[k][KEYS_ORDER[model]]
        if conv_key is not None:
            return conv_key

    return key


class CFDData(logtools.LogClass):
    """
    A class to load and access CFD data from the HDF5 files.

    Attributes
    ----------
    model : {"RANS", "SBES"}
        The CFD model used (e.g. "RANS" or "SBES").
    hps : float
        The HPS value used (0 to 1, only two decimals used by rounding)
    full_path : str
        The full path to the HDF5 file containing the CFD data.
    h5data : h5py.File
        The loaded HDF5 file containing the CFD data.
    flowsol : h5py.Dataset
        The dataset containing the flow solution data.

    Methods
    -------
    flowsol(str) -> array of float
        Get the data for a given key from the flow solution dataset.
    """

    __dict__: dict[str, object]

    def __init__(
        self,
        model: AvailableCFDModels,
        hps: float,
        *,
        default_block: str = "burner",  # aai_plenum or burner
        loglevel: int | None = None,
        mechanism_for_gas: str = mechanisms.z79,
        override_fpath: tuple[str] | str | None = None,
    ) -> None:
        """
        Initialize the CFDData object by loading the appropriate HDF5 file based on the model and HPS.

        Parameters
        ---------
        model : {"RANS", "SBES"}
            The CFD model used.
        hps : float
            The HPS value used (0 to 1, only two decimals used by rounding).
        default_block : str, default "burner"
            The default block to use when no block is specified.
        loglevel : int, default 1
            The log level to use.
            0 suppresses all logs.
        mechanism_for_gas : str, default "z79.yaml"
            The mechanism to use for the gas.
            Only used for calculating outlet emissions with `species_emissions`.
        override_fpath : tuple of str, optional
            If provided, the path to the HDF5 file to load, relative to the CFD data directory.
            This overrides the model and HPS parameters.
        """
        self.loglevel = loglevel

        self.model = model
        self.hps = hps

        if override_fpath is not None:
            self.full_path = (
                cfd_path(*override_fpath) if isinstance(override_fpath, tuple) else cfd_path(override_fpath)
            )
        else:
            self.full_path = cfd_path(filenames[model][f"{self.hps:.2f}"])
        self.h5data = h5py.File(str(self.full_path), "r")

        self.default_block = default_block

        # (surface, block) => (list of CFD_Cell, list of CFD_CellFace)
        self.cells_and_faces = CFDCellsAndFaces(self)

        self.mechanism_for_gas = mechanism_for_gas
        self.mult_factor_to_full = FACTOR_TO_FULL[model]  # e.g. RANS is only 60 deg slice

    @classmethod
    def load_or_gen(
        cls,
        model: AvailableCFDModels,
        hps: float,
        *,
        suppress_load_error: bool = False,
        extra_fp: str = "",
        override_pkl_fp: str | None = None,
        **kwargs: Unpack[CFDDataInit_Kwargs],
    ) -> Self:
        """
        Factory to initialise the class.
        Will look for a pickled version, and only initialise manually if not available.
        Genrally not recommended, as loading pickled version can be slower than re-generating.

        Parameters
        ----------
        model : {"RANS", "SBES"}
            The CFD model used.
        hps : float
            The HPS value used (0 to 1, only two decimals used by rounding).

        suppress_load_error : bool, default False
            Whether to suppress the `TypeError` normally raised if the pickled object is not a CFDData instance
            If True, but the pickled object is not correct, a new instance is created (pickled object ignored)
        extra_fp : str, default ""
            Extra text to use in finding filename
        override_pkl_fp : str, optional
            Manually specify the path to the pickled file to load (note: relative to pickles folder).
            This means the `extra_fp` argument is ignored,
            and `model` and `hps` are only used to create a new instance if the pickled file is not found.

        **kwargs
            Additional keyword arguments to pass to the class initialisation (ignored if pickle file loaded).

        Returns
        -------
        CFDData
            The loaded or newly created CFDData instance.
        """
        cls_instance = None
        to_warn: str | None = None
        start = logtools.get_time()
        if override_pkl_fp is not None:
            load_success, loaded_obj = serializing.load_from_file(override_pkl_fp)
        else:
            load_success, loaded_obj = serializing.load_cfd_from_file(model, hps, extra_fp)

        if load_success:
            if isinstance(loaded_obj, cls):
                cls_instance = loaded_obj
                cls_instance.logtime(start, "Loaded pickled file in {:.2f} s", level=2)
                cls_instance.cells_and_faces.reset_connections_from_pickle()
                cls_instance.logtime(start, "Loaded CFDData object from file in {:.2f} s", level=1)
            elif not suppress_load_error:  # unexpected object
                raise TypeError("The serialized object is not a CFDData object.")
            else:
                to_warn = "The serialized object is not a CFDData object. A new instance will be created."

        if cls_instance is None:
            cls_instance = cls(model, hps, **kwargs)

        if to_warn is not None:  # we want to use class.warn hence save it until here
            cls_instance.warn(to_warn)

        return cls_instance

    def close(self) -> None:
        """Close the HDF5 file."""
        self.h5data.close()

    def _open_if_not_open(self) -> None:
        if not hasattr(self, "h5data") or not self.h5data:
            self.h5data = h5py.File(str(self.full_path), "r")

    def reopen(self) -> None:
        """Close and reopen the HDF5 file. Can also be called to open the file even if was closed."""
        self.close()
        self._open_if_not_open()

    def __enter__(self) -> Self:
        """Enter the context manager. Useful for `with` statements."""
        self._open_if_not_open()
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the context manager by closing the HDF5 file. Useful for `with` statements."""
        self.close()

    def __getitem__(self, key: str) -> h5py.Dataset | h5py.Group | h5py.Datatype:
        """Get the data for a given key (in essence, behave as the top-level h5py object when subscripting)."""
        if not self.h5data:
            raise RuntimeError("HDF5 file is closed, so items cannot be accessed. Please (re-)open the file first.")
        return self.h5data[key]

    @override
    def __getstate__(self) -> dict[str, object]:
        """For pickling. H5 files are not picklable, so we close and remove."""
        state = self.__dict__.copy()
        del state["h5data"]
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """For pickling. H5 files are not picklable, so we must re-open."""
        self.__dict__.update(state)
        self._open_if_not_open()

    @logtools.LogClass.logstart(message="Pickling CFDData...", level=2)
    @logtools.LogClass.logcompletion(message="CFDData pickled, in {:.2f}s", level=1)
    def pickle(self, extra: str = "") -> None:
        serializing.save_cfd_to_file(self, self.model, self.hps, extra)

    @cached_property
    def _default_cells_and_faces(self) -> tuple[list[CFD_Cell], list[CFD_CellFace]]:
        return self.cells_and_faces[False, self.default_block]

    @cached_property
    def _default_cartesian_coords(self) -> tuple[Float1DArr, Float1DArr, Float1DArr]:
        return self.coords(on_surface=False, block=self.default_block)

    @cached_property
    def default_cyl_coords(self) -> tuple[Float1DArr, Float1DArr, Float1DArr]:
        ax, ang, rad = self.coords(
            on_surface=False, block=self.default_block, xkey="ax_coord", ykey="ang_coord", zkey="rad_coord"
        )
        return ax, rad, ang

    def _block_struct(self, *, on_surface: bool = False, block: str | None = None) -> h5py.Group:
        if block is None:
            block = self.default_block

        base = "Surface" if on_surface else "Volume"

        bl_struct = self[f"Base_{base}_Elements/{block}"]
        if not isinstance(bl_struct, h5py.Group):
            raise KeyError(f"Block {block} not found in Base_{base}_Elements.")

        return bl_struct

    @staticmethod
    def _get_dataset_from_struct(block_struct: h5py.Group, key: str) -> h5py.Dataset:
        data = block_struct[key]
        if not isinstance(data, h5py.Dataset):
            raise TypeError(f"Data for key {key} on block {block_struct} is not a dataset.")
        return data

    def _get_dataset_from_block(self, key: str, *, on_surface: bool = False, block: str | None = None) -> h5py.Dataset:
        block_struct = self._block_struct(on_surface=on_surface, block=block)
        return self._get_dataset_from_struct(block_struct, key)

    def coords(
        self,
        *,
        on_surface: bool = False,
        block: str | None = None,
        xkey: str = "x_coord",
        ykey: str = "y_coord",
        zkey: str = "z_coord",
    ) -> tuple[Float1DArr, Float1DArr, Float1DArr]:
        """
        Get the coordinates of the points in the CFD data.

        Parameters
        ---------
        on_surface : bool, optional
            Whether to retrieve coordinates from the surface (default: False).
        block : str, optional
            The block to retrieve coordinates from (e.g. "burner").
        xkey, ykey, zkey : str, optional
            The keys for the x, y, and z coordinates in the dataset (default: "x_coord", "y_coord", "z_coord").

        Returns
        -------
        tuple (len 3) of 1-D array of float
            The x, y, and z coordinates of the points.
        """
        x = self.flowsol(xkey, on_surface=on_surface, block=block)
        y = self.flowsol(ykey, on_surface=on_surface, block=block)
        z = self.flowsol(zkey, on_surface=on_surface, block=block)

        return x, y, z

    @overload
    def flowsol(
        self,
        key: str | _CalculatedDataKey,
        *,
        on_surface: bool = False,
        block: str | None = None,
        idxs: Int1DArr | None = None,
        raise_keyerror: Literal[True] = ...,
    ) -> Float1DArr: ...
    @overload
    def flowsol(
        self,
        key: str | _CalculatedDataKey,
        *,
        on_surface: bool = False,
        block: str | None = None,
        idxs: Int1DArr | None = None,
        raise_keyerror: bool = ...,  # False or unknown
    ) -> Float1DArr | None: ...
    def flowsol(
        self,
        key: str | _CalculatedDataKey,
        *,
        on_surface: bool = False,
        block: str | None = None,
        idxs: Int1DArr | None = None,
        raise_keyerror: bool = True,
    ) -> Float1DArr | None:
        """
        Get the data for a given key from the flow solution dataset.

        Parameters
        ---------
        key : str
            The key for the data to retrieve (e.g. "Y_H2").
        on_surface : bool, optional
            Whether to retrieve data from the surface (default: False).
        block : str, optional
            The block to retrieve data from (e.g. "burner").

        Returns
        -------
        array of float
            The data corresponding to the given key.
        """
        conv_key = key if isinstance(key, _CalculatedDataKey) else data_key(self.model, key)
        if isinstance(conv_key, _CalculatedDataKey):
            return conv_key.get(lambda k: self.flowsol(k, on_surface=on_surface, block=block, idxs=idxs))

        try:
            dataset = self._get_dataset_from_block(f"CellData/{conv_key}/ data", on_surface=on_surface, block=block)
        except KeyError as e:  # just make the message clearer
            msg = f"Key {key} ({conv_key}) not found in CellData."
            if raise_keyerror:
                raise KeyError(msg) from e
            self.error(msg)
            return None

        data_arr: Float1DArr = dataset[()]

        if idxs is not None:
            idxd_arr: Float1DArr = data_arr[idxs]
            return idxd_arr
        return data_arr

    def flowsol_intop(
        self,
        key: str | _CalculatedDataKey,
        operation: FlowSolIntegralOperations,
        *,
        on_surface: bool = False,
        block: str | None = None,
        idxs: Int1DArr | None = None,
        further_keys: Iterable[str] = (),
    ) -> float:
        """
        Get the result of applying an (integral) operation to the data for a given key from the flow solution dataset.

        Parameters
        ---------
        key : str
            The key for the data to retrieve (e.g. "Y_H2").
        operation : {"sum", "mean", "max", "min", "weighted_avg", "gasmass_avg", "liqmass_avg"}
            The integral operation to apply to the data.
        on_surface : bool, optional
            Whether to retrieve data from the surface (default: False).
        block : str, optional
            The block to retrieve data from (e.g. "burner").
        idxs : array of int, optional
            The indices of the data to include in the operation (by default, includes all data).
        further_keys : iterable of str, optional
            Additional keys to retrieve from the flow solution dataset (e.g. "rho").
            These are used for integral methods that require other keys, e.g. weighted average.
            Ignored if the operation does not require further keys (e.g. "sum" or "mean").

        Returns
        -------
        float
            The result of applying the operation to the data corresponding to the given key.
        """
        data_arr = self.flowsol(key, on_surface=on_surface, block=block, idxs=idxs)

        simple_np_ops = {
            "sum": lambda: np.sum(data_arr),
            "mean": lambda: np.mean(data_arr),
            "max": lambda: np.max(data_arr),
            "min": lambda: np.min(data_arr),
        }
        if operation in simple_np_ops:
            return simple_np_ops[operation]()

        if operation == "weighted_avg":
            further_data = [self.flowsol(k, on_surface=on_surface, block=block, idxs=idxs) for k in further_keys]
            if len(further_data) == 0:
                raise ValueError("Weighted average requires at least one further key for weighting.")
            weights: Float1DArr = np.vstack(further_data).prod(axis=0)
            return (data_arr * weights).sum() / weights.sum()

        if operation == "gasmass_avg":
            return self.flowsol_intop(
                key, "weighted_avg", on_surface=on_surface, block=block, idxs=idxs, further_keys=("cell_volume", "rho")
            )
        if operation == "liqmass_avg":
            return self.flowsol_intop(
                key,
                "weighted_avg",
                on_surface=on_surface,
                block=block,
                idxs=idxs,
                further_keys=("liq_volume", "liq_density"),
            )

        raise ValueError(f"Invalid operation: {operation}.")

    def _outlet_value(
        self,
        key: str,
        outlet_surface: str = "outlet",
        int_operation: FlowSolIntegralOperations = "gasmass_avg",
        further_keys: Iterable[str] = (),
    ) -> float:
        """
        Get the value of a given key at the outlet surface.

        Parameters
        ---------
        key : str
            The key for the data to retrieve (e.g. "Y_H2").
        outlet_surface : str, default "outlet"
            The name of the outlet surface.
        int_operation : {"sum", "mean", "max", "min", "weighted_avg", "gasmass_avg", "liqmass_avg"}
            The method to use for 'integrating' the data (e.g. "sum", "mean", "weighted_avg").
            By default, uses "gasmass_avg" for mass-averaged values at the outlet.
        further_keys : iterable of str, optional
            Additional keys to retrieve from the flow solution dataset (e.g. "rho").
            These are used for integral methods that require other keys, e.g. weighted average
            Ignored if the operation does not require further keys (e.g. "sum" or "mean").

        Returns
        -------
        float
            The data corresponding to the given key at the outlet surface.
        """
        return self.flowsol_intop(
            key,
            int_operation,
            on_surface=True,
            block=outlet_surface,
            further_keys=further_keys,
        )

    @cached_property
    def available_species(self) -> set[str]:
        """
        Get all available species in the CFD data.

        Returns
        -------
        set of str
            The set of available species.
        """
        cell_data = self._block_struct(on_surface=False, block=None)["CellData"]
        if not isinstance(cell_data, h5py.Group):  # should never happen
            raise TypeError("Unexpected error: CellData is not a group.")
        return {sp for sp in SPECIES if data_key(self.model, sp) in cell_data}

    @cached_property
    def available_flowkeys(self) -> set[str]:
        """
        Get the set of available data keys in the CFD data.

        Returns
        -------
        set of str
            The set of available data keys.
        """
        cell_data = self._block_struct(on_surface=False, block=None)["CellData"]
        if not isinstance(cell_data, h5py.Group):  # should never happen
            raise TypeError("Unexpected error: CellData is not a group.")
        return {k for k in DATA_KEYS if data_key(self.model, k) in cell_data}

    @cached_property
    def _gas(self) -> ct.Solution:
        return init_gas(self.mechanism_for_gas)

    @overload
    def species_emissions(
        self,
        species: list[str] | None = ...,
        out_basis: Literal["mass", "mole"] = ...,
        **kwargs: Unpack[chemtools.ConcentrationUnits_Kwargs_NoBasis],
    ) -> dict[str, float]: ...

    @overload
    def species_emissions(
        self,
        species: str,
        out_basis: Literal["mass", "mole"] = ...,
        **kwargs: Unpack[chemtools.ConcentrationUnits_Kwargs_NoBasis],
    ) -> float: ...

    def species_emissions(
        self,
        species: str | list[str] | None = None,
        out_basis: Literal["mass", "mole"] = "mole",
        **kwargs: Unpack[chemtools.ConcentrationUnits_Kwargs_NoBasis],
    ) -> Mapping[str, float] | float:
        mass_fractions = {k: self._outlet_value(k) for k in self.available_species}

        fractions_XorY = chemtools.X_from_Y(mass_fractions, gas=self._gas) if out_basis == "mole" else mass_fractions
        full_kwargs: chemtools.ConcentrationUnits_Kwargs = {
            "unit_in": "fraction",
            "basis": out_basis,  # already matches fractions basis
            "gas": self._gas,
            **kwargs,
        }
        conv_fractions = chemtools.concentration_units(fractions_XorY, **full_kwargs)

        if species is None:
            return conv_fractions

        if isinstance(species, str):
            return conv_fractions[species]

        return {s: conv_fractions[s] for s in species}

    def sol_on_grid[T: Float1DArr | Float2DArr](
        self,
        key: str,
        grid_x: T,
        grid_y: T,
        *,
        on_surface: bool = False,
        block: str | None = None,
        ax_coord_key: str = "ax_coord",
        rad_coord_key: str = "rad_coord",
        griddata_kwargs: GridDataKwargs | None = None,
    ) -> T:
        """
        Get the data for a given key from the flow solution dataset, on a grid.

        Parameters
        ---------
        key : str
            The key for the data to retrieve (e.g. "Y_H2").
        grid_x, grid_y : array of float
            The x and y coordinates of the grid points. If 2D, should be as if generated by `np.meshgrid`.
        block : str, optional
            The block to retrieve data from (e.g. "burner").
        on_surface : bool, optional
            Whether to retrieve data from the surface (default: False).
        ax_coord_key : str, default "ax_coord"
            The key for the axial coordinates.
        rad_coord_key : str, default "rad_coord"
            The key for the radial coordinates.
        griddata_kwargs : dict, default {"method": "linear"}
            Additional keyword arguments to pass to the griddata function.

        Returns
        -------
        array of float
            The data corresponding to the given key.
        """
        data = self.flowsol(key, on_surface=on_surface, block=block)

        # Get the data for the flow solution
        ax_coord = self.flowsol(ax_coord_key, on_surface=on_surface, block=block)
        rad_coord = self.flowsol(rad_coord_key, on_surface=on_surface, block=block)
        griddata_kwargs = griddata_kwargs if griddata_kwargs is not None else {"method": "linear"}

        # variable will have type T anyways, but griddata returns an untyped shape
        # which is different from normal numpy returns and mypy cannot infer properly, even with like g: T = griddata()
        return cast("T", griddata((ax_coord, rad_coord), data, (grid_x, grid_y), **griddata_kwargs))

    @cache_keepsignature
    def gridcoords(
        self, *, block: str | None = None, on_surface: bool = False
    ) -> tuple[Float1DArr, Float1DArr, Float1DArr]:
        """
        Get the grid coordinates.

        Returns
        -------
        tuple of 1-D array of float
            The grid coordinates (x, y, z).
        """
        datasets = tuple(
            self._get_dataset_from_block(f"GridCoordinates/Coordinate{c}/ data", on_surface=on_surface, block=block)
            for c in "XYZ"
        )
        x: Float1DArr = datasets[0][()]
        y: Float1DArr = datasets[1][()]
        z: Float1DArr = datasets[2][()]
        return x, y, z

    @profile_keepsignature
    def get_cells_and_faces(self, *, on_surface: bool, block: str) -> tuple[list[CFD_Cell], list[CFD_CellFace]]:
        t_start = t_counter = logtools.get_time()

        block_st = self._block_struct(on_surface=on_surface, block=block)

        # we know 'anything/ data' returns a Dataset, but we need to tell the type checker!
        # both strictly increasing
        f_offset: Int1DArr = self._get_dataset_from_struct(block_st, "Elem_NFACE_n/ElementStartOffset/ data")[()]
        ngon_offset: Int1DArr = self._get_dataset_from_struct(block_st, "Elem_NGON_n/ElementStartOffset/ data")[()]

        f_conn: Int1DArr = self._get_dataset_from_struct(block_st, "Elem_NFACE_n/ElementConnectivity/ data")[()]
        f_conn -= np.min(f_conn)  # indexed to Ncells+1 for some reason
        ngon_conn: Int1DArr = self._get_dataset_from_struct(block_st, "Elem_NGON_n/ElementConnectivity/ data")[()]
        ngon_conn -= 1  # 1-indexed by default for some reason

        t_counter = self.logtime(t_counter, "Obtained face and cell connections in {:.2f} s", level=2, flush=True)

        vertices_per_face = np.split(ngon_conn, ngon_offset[1:-1])  # this takes a while. any way to optimise?

        t_counter = self.logtime(t_counter, "Building faces after {:.2f} s", level=1, flush=True)

        def func_fdd(vtx: Int1DArr) -> CFD_CellFace:
            return CFD_CellFace(self, vtx, on_surface=on_surface, block=block)

        face_list_repeated = []
        faces_def_dict: freezekeydefaultdict[Int1DArr, CFD_CellFace] = freezekeydefaultdict(func_fdd)
        t_loop = t_counter
        for i, vertices in enumerate(vertices_per_face):
            if i % 1_000_000 == 0 and i != 0:
                t_loop = self.logtime(t_loop, f"Face {i}, took {{:.2f}} s", level=2, flush=True)

            cf = faces_def_dict[vertices]  # create new face if not already in dict, otherwise get existing one
            face_list_repeated.append(cf)

        # free up memory
        del vertices_per_face
        del faces_def_dict
        t_counter = self.logtime(t_counter, "Successfully built faces, in {:.2f} s", level=1, flush=True)

        # Now associate cells and faces
        cell_list = []
        faces_per_cell = np.split(f_conn, f_offset[1:-1])
        for i, f_idx in enumerate(faces_per_cell):
            faces = [face_list_repeated[i] for i in f_idx]
            cell = CFD_Cell(i, f_idx, faces, self, on_surface=on_surface, block=block)
            cell_list.append(cell)
            for face in faces:
                face.cells.append(cell)

        t_counter = self.logtime(t_counter, "Successfully built cells, in {:.2f} s", level=1)
        self.logtime(t_start, "Cells and Faces generated in {:.2f}s", level=1, flush=True)

        return cell_list, face_list_repeated


class CFD_Cell:
    def __init__(
        self,
        idx: int,
        face_idxs: Int1DArr,
        faces: Collection[CFD_CellFace],
        cfd_data: CFDData,
        *,
        on_surface: bool = False,
        block: str | None = None,
    ):
        """
        Initialize a CFD cell.

        Parameters
        ---------
        idx : int
            The index of the cell in the CFD data.
        face_idxs : array of int
            The indices of the faces that make up the cell.
        faces : collection of CFD_CellFace
            The faces that make up the cell.
        cfd_data : CFDData
            The CFDData object containing the CFD data.
        """

        self.idx = idx

        self.cfd_data = cfd_data
        self.block = block if block is not None else cfd_data.default_block
        self.on_surface = on_surface

        self.face_idxs = face_idxs
        self.faces = faces

    def flowsol(self, key: str) -> float:
        """
        Get the data for this cell, for a given key from the flow solution dataset.

        Parameters
        ---------
        key : str
            The key for the data to retrieve (e.g. "Y_H2").

        Returns
        -------
        float
            The data corresponding to the given key.
        """
        val: float = self.cfd_data.flowsol(key, on_surface=self.on_surface, block=self.block)[self.idx]
        return val

    @override
    def __hash__(self) -> int:
        # not calling hash as if x is a non-negative int, then hash(x) == x
        return self.idx

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CFD_Cell):
            return NotImplemented
        return self.idx == other.idx

    @cached_property
    def coords(self) -> tuple[float, float, float]:
        x = self.flowsol("x")
        y = self.flowsol("y")
        z = self.flowsol("z")
        return (x, y, z)


class CFD_CellFace:
    __dict__: dict[str, object]

    def __init__(
        self,
        cfd_data: CFDData,
        vertex_indices: Sequence[int] | Int1DArr,
        *,
        block: str,
        on_surface: bool,
    ):
        self.cfd_data = cfd_data
        self.vtx_indices = vertex_indices
        self.block = block
        self.on_surface = on_surface  # not sure this is useful for a cell face but worst case it's just not used

        # These will eventually be filled.
        self.cells: list[CFD_Cell] = []

    @cached_property
    def _frozen_vtx_indices(self) -> frozenset[IntType]:
        return frozenset(self.vtx_indices)

    @override
    def __hash__(self) -> int:
        return hash(self._frozen_vtx_indices)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CFD_CellFace):
            return NotImplemented
        return self._frozen_vtx_indices == other._frozen_vtx_indices

    @cached_property
    def coords(self) -> Float2DArr:
        grid_x, grid_y, grid_z = self.cfd_data.gridcoords(block=self.block, on_surface=self.on_surface)
        coord_arr: Float2DArr = np.array((grid_x[self.vtx_indices], grid_y[self.vtx_indices], grid_z[self.vtx_indices]))
        return coord_arr

    @cached_property
    def centre_coords(self) -> Float1DArr:
        c_coord_arr: Float1DArr = np.mean(self.coords, axis=1)
        return c_coord_arr

    @cached_property
    def area_and_normal(self) -> tuple[float, Float1DArr]:
        # based on https://math.stackexchange.com/a/3207992 (triangulate shape from starting point)
        vA_x = self.coords[:, 1:] - self.coords[:, :1]  # vectors from the first point ("A") to each other point
        triangle_normals = np.cross(vA_x[:, :-1], vA_x[:, 1:], axis=0)
        # We can go sum -> norms or norms -> sum. Opt 1 means concave polygons work too
        # Although note that the points are not perfectly planar, so results differ slightly (~0.1%) even for convex!
        area: float = 0.5 * np.linalg.norm(np.sum(triangle_normals, axis=1))

        nv = vectors.unit_vector(triangle_normals[:, 0])

        return area, nv

    @cached_property
    def normal_vector(self) -> Float1DArr:  # goes from cell 0 to cell 1
        return self.area_and_normal[1]

    @cached_property
    def area(self) -> float:
        return self.area_and_normal[0]

    @cache_keepsignature
    def mass_flow(self, own_cell: CFD_Cell | None = None) -> float:
        # positive for V aligned with normal (i.e. flow from cell 0 to cell 1)
        V_vec_lst = tuple(self.flowsol(f"V_{c}") for c in "XYZ")
        V_vec: Float1DArr = np.array(V_vec_lst)
        rho = self.flowsol("rho")
        mf: float = rho * self.area * np.dot(V_vec, self.normal_vector)

        # A cell calling this wants a positive flow if it is entering that cell
        if own_cell is not None and self.is_before(own_cell):
            mf = -mf

        return mf

    # not cached in case this is called before full instantiation
    @property
    def at_wall(self) -> bool:
        return len(self.cells) == 1

    @property
    def cell_idxs(self) -> list[int]:
        return [c.idx for c in self.cells]

    def is_before(self, own_cell: CFD_Cell) -> bool:  # assumes called by cell connected
        return own_cell is self.cells[0]

    @overload
    def get_connected(self, own_cell: CFD_Cell, *, certain: Literal[True]) -> tuple[Literal[True], CFD_Cell]: ...
    @overload
    def get_connected(
        self, own_cell: CFD_Cell, *, certain: bool = ...
    ) -> tuple[Literal[True], CFD_Cell] | tuple[Literal[False], None]: ...

    def get_connected(
        self, own_cell: CFD_Cell, *, certain: bool = False
    ) -> tuple[Literal[True], CFD_Cell] | tuple[Literal[False], None]:
        """
        Get the other cell connected to this face.

        Parameters
        ----------
        own_cell: CFD_Cell
            The known cell, of which the pair should be returned
        certain: bool, default False
            Whether the caller is certain that there is a cell connected.
            Speeds up the lookup, which is useful in long iterations, but risks an IndexError

        Returns
        -------
        bool
            Whether the connected cell was found. False is the cell is at a wall, or the connection is not yet known.
        CFD_Cell or None
            The connected cell. None if not found

        Raises
        ------
        ValueError
            If `own_cell` is not one of the cells connected to this face.
        """
        if not certain and self.at_wall:
            return False, None
        if own_cell is self.cells[0]:
            return True, self.cells[1]
        if own_cell is self.cells[1]:
            return True, self.cells[0]

        raise ValueError("get_connected was called by a cell not connected to the face")

    _expected_cells_per_face: Final = 2

    def flowsol(self, key: str) -> float:
        """
        Get the value of some variable at the cell face.
        This is the average of the cell before and after.
        Note that this is not useful for cells at the wall, which will error.

        Parameters
        ---------
        key : str
            The key for the data to retrieve (e.g. "Y_H2").

        Returns
        -------
        float
            The value of the variable at the cell face.

        Raises
        ------
        ValueError
            If the cell face is at the wall, not fully initialized, or too many cells.
        """

        if len(self.cells) != self._expected_cells_per_face:
            if len(self.cells) <= 1:
                raise ValueError(
                    "CellFace is at wall, or not fully initialized.",
                    "Please ensure both the cell before and after have been assigned to use flowsol.",
                )

            raise ValueError("More than 2 cells assigned were assigned to this face. Solution cannot be calculated")

        cellsol = self.cfd_data.flowsol(key, on_surface=self.on_surface, block=self.block)
        sol_before: float = cellsol[self.cells[0].idx]
        sol_after: float = cellsol[self.cells[1].idx]

        return (sol_before + sol_after) / 2  # average of cell before and after

    @override
    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        # override the cell_idxs property with current value
        state["cell_idxs"] = [c.idx for c in self.cells]
        del state["cells"]
        return state

    # unpickling (not using __setstate__ as we need the cell list to be instantiated)
    def reset_cells_from_idxs(self, cell_list: list[CFD_Cell]) -> None:
        if "cells" in self.__dict__:
            return
        self.cells = [cell_list[idx] for idx in self.cell_idxs]
        # del self.cell_idxs


class CFDCellsAndFaces(UserDict[tuple[bool, str], tuple[list[CFD_Cell], list[CFD_CellFace]]]):
    def __init__(self, cfd_data: CFDData) -> None:
        self.cfd_data = cfd_data
        super().__init__()

    def __missing__(self, key: tuple[bool, str]) -> tuple[list[CFD_Cell], list[CFD_CellFace]]:
        """
        Get the cells and faces for a given key.
        This function serves to help performance, and not initialise cells and faces until needed.
        """
        # if not a valid key, this will raise a KeyError, as expected from __missing__
        self[key] = c_and_f = self.cfd_data.get_cells_and_faces(on_surface=key[0], block=key[1])
        return c_and_f

    def reset_connections_from_pickle(self) -> None:
        for cells, faces in self.values():
            s = logtools.get_time()
            for face in faces:
                face.reset_cells_from_idxs(cells)
            self.cfd_data.logtime(s, f"Resetting connections for {len(cells)} cells took {{:.2f}} s", level=2)
