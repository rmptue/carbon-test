# Library Usage And Credits (Model Release)

## Scope
This document inventories external libraries imported by the current `carbontipping_abm` package, explains where they are used in the latest model build, and records attribution/credit metadata for thesis and software appendix use.

Inventory basis:
- Static import scan of `carbontipping_abm/**/*.py`
- Local runtime metadata check (`importlib.metadata`) in the active environment
- Cross-check against current model behaviors in:
  - `carbontipping_abm/model.py`
  - `carbontipping_abm/carbon_market.py`
  - `carbontipping_abm/tipping_analysis.py`
  - `carbontipping_abm/dashboard_live.py`

## Third-Party Libraries
| Library | Current status (local env) | How it is used in current model files | Main files | Source / project page | License / credit note |
|---|---|---|---|---|---|
| `mesa` | Installed (`3.5.1`) | Core ABM scaffold (`Model`, `Agent`, `DataCollector`), run-loop ownership, agent data collection | `carbontipping_abm/model.py`, `carbontipping_abm/agents.py` | https://mesa.readthedocs.io/ ; https://github.com/projectmesa/mesa | Apache-2.0 (credit: Project Mesa contributors) |
| `numpy` | Installed (`2.4.2`) | RNG streams, numeric transforms, availability/outage variance schedules, vectorized helper calculations, plotting support arrays | `carbontipping_abm/model.py`, `carbontipping_abm/carbon_market.py`, `carbontipping_abm/tipping_analysis.py`, `carbontipping_abm/dashboard_live.py` | https://numpy.org ; https://github.com/numpy/numpy | BSD-style (credit: NumPy developers) |
| `pandas` | Installed (`2.3.3`) | CSV/Excel ingestion, run-summary tables, right-panel outputs, cumulative/statistical reporting tables | `carbontipping_abm/data_loader.py`, `carbontipping_abm/model.py`, `carbontipping_abm/tipping_analysis.py` | https://pandas.pydata.org ; https://github.com/pandas-dev/pandas | BSD 3-Clause (credit: pandas contributors) |
| `scipy` | Installed (`1.16.2`) | Dispatch LP solve (`scipy.optimize.linprog`) and sparse matrix build for LP constraints (`scipy.sparse`) | `carbontipping_abm/model.py` | https://scipy.org ; https://github.com/scipy/scipy | BSD 3-Clause (credit: SciPy contributors) |
| `matplotlib` | Installed (`3.10.7`) | Embedded dashboard charts (including PSAM explorer), tipping-study figures, right-panel and chapter figure generation | `carbontipping_abm/dashboard_live.py`, `carbontipping_abm/model.py`, `carbontipping_abm/tipping_analysis.py` | https://matplotlib.org ; https://github.com/matplotlib/matplotlib | Matplotlib license (BSD-compatible; credit: Matplotlib Development Team) |
| `geopandas` | Optional import (not installed in current env) | Optional GIS shapefile loading pathway in data loader (`load_map`) | `carbontipping_abm/data_loader.py` | https://geopandas.org ; https://github.com/geopandas/geopandas | BSD 3-Clause (credit: GeoPandas contributors) |

## Python Standard Library Modules In Use
These modules are part of Python (PSF License) and generally do not need standalone third-party citation in thesis software credits.

Observed imports in current `carbontipping_abm` package:
- `argparse`
- `ast`
- `concurrent.futures`
- `csv`
- `dataclasses`
- `datetime`
- `gc`
- `hashlib`
- `json`
- `math`
- `os`
- `pathlib`
- `queue`
- `re`
- `subprocess`
- `sys`
- `threading`
- `time`
- `tkinter`
- `typing`
- `urllib.request`

Python standard library references:
- https://docs.python.org/3/library/
- https://www.python.org/

## Usage Notes By Subsystem (Model Release)
### Core ABM, dispatch, and carbon coupling
- Mesa manages model/agent structure and data collection.
- SciPy powers constrained LP dispatch solves (including soft-ToP slack handling).
- NumPy supports annual stochastic draws, machine-availability variance, and numeric transforms.
- pandas structures model outputs and audit tables for parity/carbon-flow diagnostics.

### Tipping-study orchestration and analytics
- `concurrent.futures.ProcessPoolExecutor` manages parallel tipping runs with queue controls.
- pandas and NumPy build run-level and policy-level summaries.
- Matplotlib renders EOI/right-panel and cumulative analysis figures.

### Dashboard and communication layer
- Tkinter/ttk provides desktop interface and controls.
- Matplotlib embeds interactive visual components (including PSAM logic explorer).
- Standard-library subprocess/thread/queue modules support long-run task orchestration and status updates.

## Attribution Guidance For Thesis / Reports
Recommended citation/credit practice:
1. In Methods, name core stack explicitly: Mesa, NumPy, pandas, SciPy, Matplotlib.
2. In software appendix, include project links from the table above.
3. If GIS map loading path is used, include GeoPandas attribution.
4. Keep repository `LICENSE` and any citation metadata (`CITATION.cff`) with archival package.

## Reproducibility Note
To refresh this document after code/env changes:
1. Re-run import inventory over `carbontipping_abm/**/*.py`.
2. Re-check installed versions in the active environment.
3. Update `Last updated`, version fields, and subsystem usage notes.
