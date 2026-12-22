# CFD-CRN Setup for a Kerosene-H2 Burner

This repository contains the software developed for and during the master's thesis [[1]](#1) of Diogo S.C. Fernandes (@diogoscf), at [Delft University of Technology](https://tudelft.nl/).



## Running

Before running any code, install all required dependencies by running `uv sync` in your terminal.

If needed, install `uv` by following your preferred method on the [official website](https://docs.astral.sh/uv/getting-started/installation/).

Cases can be easily run by using the `run.py` file. Please run `python run.py --help` for information on using it via command line arguments.



## Development

The code is typed and formatted strictly (except for development files), using `mypy` and `ruff` respectively. To use these, run `uv sync --dev`.

Tests are run using `pytest`, on the `tests/` folder.

`tox` is used to run tests, formatter, linter, and type checker all at once.



## Code Layout

The source code is located in the `CFDCRN_KeroH2/` folder and is written in Python 3.14. Other python versions may also work, but have not been tested.

The code is split into several parts: one dealing with CFD intake (including clustering), in the `CFD/` subfolder, and one dealing with the CRN, in the `CRN/` subfolder. The `bridge/` subfolder contains the links between the two parts, including the most useful function: `run_stack`, which allows one to go directly from a CFD data file to a CRN solution. Other subfolders are mostly composed of helper functions.




## Input/Output

### CFD Intake

The code expects the CFD files to be in CGNS HDF5 format, with the structure like that used by [Paraview](https://www.paraview.org/).

If the data is not in such a format, it can be converted easily with Paraview, by importing the data and then using `File > Save Data` and selecting the CGNS format.
If Paraview crashes while exporting, it is most likely due to a memory error because the dataset is too big. Unfortunately, the only known solution is using a computer with more RAM available.

The CFD files should be placed in the  `input_data/CFD` folder. Default names for the files for certain CFD model-HPS combinations are stored in the `filenames` dictionary within `CFDCRN_KeroH2/CFD/data_intake.py`. The filename can also be specified at runtime when calling `CFDData`, using the `override_fpath` keyword argument.



### Chemical Mechanisms

Chemical mechanisms should be placed in the `input_data/kinetic_mechanisms` folder, and should be in the Cantera YAML format. The function `init_gas` from `CFDCRN_KeroH2.chem` supports a filename within this folder as an input to load the mechanism.

Several mechanisms are available by default, and exposed in `CFDCRN_KeroH2.chem.mechanisms`. Note that these are just aliases for strings, and must therefore be used as `init_gas(mechanism.XYZ)`. Using `init_gas_kero(mechanism.XYZ)` with a supported mechanism will also return the associated kerosene surrogate composition.

For more information on the mechanisms, please consult [this page](https://chemistry.cerfacs.fr/en/chemical-database/mechanisms-list/).


### CRN Layout

Given how time-consuming generating a CRN layout can be, especially from large CFD data files, it is useful to store the layout in an in-between step. By providing the `fname` keyword argument to `CFDCRN_KeroH2.bridge.run_stack` (or `CFDCRN_KeroH2.bridge.load_or_gen_layout`), the function automatically tries to load a layout saved with that filename, and will save the generated layout to that file after any processing. The layouts are saved as pickle files in `pickles/CRN_layout`. 


### CRN Solution

After a CRN is solved (e.g. using `run_stack()`), several files are saved (assuming the output is not turned off). A graph showing the (simplified) state of the CRN is saved in `output_data/CRN_graph` in both PDF and graphviz ormat, and the full state is saved as a CSV file in `output_data/CRN_graph`. 

The CRN model object (`CRN_HOPE` class) is also pickled and saved in the `pickles/CRN` folder. Note that due to some Cantera objects not being pickleable, they are reconstructed when unpickling, which may mean some information is lost.

## Licence and Citation

This software is available under the GNU GPL v3.0 licence (see `LICENSE` file).

To cite it, please cite the associated thesis:

<a id="1">[1]</a> Fernandes, D. S.C., *CFD-CRN Method for a Multi-Fuel Kerosene-H2 burner*, Master's thesis, Delft University of Technology, 2026. https://repository.tudelft.nl/record/uuid:TBD  <!--TODO: update with actual repository link -->

A bibtex citation is provided in `citation.bib` for convenience.