> [!IMPORTANT]
> **Research archive · Higher-order Powell fits**
>
> Compared with `master`, this branch extends the PSFlet position model through spatial degree seven, adds optional orthogonal search directions for Powell, and lets the spatial and log-wavelength degrees be set independently. Powell fits image intensity directly.
>
> The change selected for implementation was to increase the original CRISPY fit from polynomial order 3 to 5. This reduced the median PSFlet position error on the 560 nm DST2 frame from 0.3652 to 0.1207 px. The [research handoff](PSFLET_FIT_HANDOFF.md) includes the archived plots, the orthogonal-fit experiments, and reproduction steps.

# CRISPY

## The Coronagraph and Rapid Imaging Spectrograph in Python

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-GNU%20GPLv3-green.svg)](LICENSE)

**CRISPY** simulates integral field spectrographs - originally built around the since-descoped Roman Space Telescope integral field spectrograph, and since extended to lab testbeds such as PISCES and DST2 - with high-fidelity modeling of optical effects, detector characteristics, and data reduction pipelines. Beyond simulation, CRISPY includes a mature set of tools for wavelength-calibration diagnostics, least-squares spectral extraction, and IFS data-cube visualization built up from real lab and testbed data.

---

## Features

- **IFS Simulation**: modeling of PISCES and DST2 integral field spectrographs, and more.
- **Polychromatic Processing**: full spectral cube generation and analysis
- **Multiple Configurations**: swap between instrument parameter sets (WFIRST, PISCES, DST2, HCIFS) without touching the core pipeline
- **Wavelength Calibration & Troubleshooting**: dispersion-solution fitting (`locate_psflets.py`, `wavecal.py`) with diagnostic plots for evaluating fit quality
- **Data Reduction Tools**: least-squares and optimal extraction, IFS cube visualization, a modern multithreading backend
- **Python 3.8+**

---

## Quick Start

### Prerequisites
- Python 3.8+ and `pip`

### Installation

Install directly into your existing Python environment:

```bash
git clone https://github.com/mjrfringes/crispy.git
cd crispy
pip install -e .
```

A dedicated environment isn't required to use CRISPY for analysis. If you want the full development setup (Jupyter notebooks, Sphinx docs), a conda environment is provided:

```bash
conda env create -f environment.yml
conda activate crispy
pip install -e .
```

---

## Running Tests

Run pytest from the repository root in the Python environment where you installed
CRISPY. The Conda development environment includes pytest. If you use another
environment, install it with `python -m pip install "pytest>=7.0"`.

For a quick environment check, run `python -m pytest -m smoke`. These tests check
scientific and CRISPY imports, create an image, and verify that the WFIRST
configuration points to the wavelength reference file.

```bash
python -m pytest -m "not experimental"                  # standard suite
python -m pytest                                        # include experimental tests
python -m pytest -m "working and not experimental"      # known-working tests
python -m pytest -m "unit and not experimental"         # unit tests
python -m pytest -m "integration and not experimental"  # integration tests
python -m pytest -m "not slow and not experimental"      # skip slow tests
python -m pytest --help                                 # all options
```

With `pytest-cov` installed, run `python -m pytest -m "not experimental" --cov=crispy --cov-report=term --cov-report=html` to generate coverage reports.

**TODO:** the tests were not updated from the original fork of this repository. They should be re-evaluated at some point: several pass while checking very little (for example, assertions that accept initial values or end in `assert True`), and those are marked with TODO comments in the test files.

---

## Usage Examples

### Basic IFS Simulation
```python
import numpy as np
from crispy.configs.WFIRST import params
from crispy.IFS import polychromeIFS
from crispy.tools.image import Image
from astropy.io import fits

# Load WFIRST parameters and use the bundled wavelength solution and QE table.
par = params.Params()

# Use Gaussian PSFs and return the detector image in memory.
par.gaussian = True
par.PSFLetPositions = False
par.saveDetector = False
par.savePoly = False
par.saveRotatedInput = False
par.saveLensletPlane = False

# Create input cube (wavelength, x, y)
wavelengths = np.linspace(620, 700, 5)  # nm
input_cube = np.ones((len(wavelengths), 64, 64))

# Wrap in Image object with required header keywords
header = fits.PrimaryHDU().header
header['PIXSIZE'] = 0.1  # λ/D
header['LAM_C'] = 0.75   # microns (center wavelength)
input_image = Image(data=input_cube, header=header)

detector_image = polychromeIFS(par, wavelengths, input_image, parallel=False)
print(f"Detector image shape: {detector_image.shape}")
```

To save detector frames, set `par.saveDetector = True`. Pass
`output_dir="./results"` to `Params` to choose where simulations and reductions
write their files. With `Params()`, those outputs go to `SimResults/` under the
current working directory and the directory is created when needed.

### Working with Different Instruments
```python
from crispy.configs.DST2 import params as dst2_params
from crispy.configs.WFIRST import params as wfirst_params

dst2_par = dst2_params.Params()
wfirst_par = wfirst_params.Params()

print(f"DST2 R = {dst2_par.R}")      # R = 125
print(f"WFIRST R = {wfirst_par.R}")  # R = 50
```

The other instrument configurations are `crispy.configs.PISCES`,
`crispy.configs.PISCES_original` (original camera), and `crispy.configs.HCIFS`.
Use `Params(wavecal_dir="/path/to/calibration")` when a workflow needs a different
calibration directory, including when generating or updating calibration files.
The bundled WFIRST files support the simulation above and wavelength calibration
inspection. Least-squares extraction needs a complete instrument calibration,
including the polychrome cube and its matching key file.

Existing scripts can still pass `codeRoot` to read data from a checkout or another
directory with the same layout. With an explicit `codeRoot`, output defaults to
its `SimResults/` directory unless you also pass `output_dir`.

### Working with Data Cubes
```python
import numpy as np
from crispy.tools.image import Image
from astropy.io import fits

# Create or load a detector image
detector_data = np.random.rand(1024, 1024) * 1000
image = Image(data=detector_data)

# Add header information
image.header['INSTRUME'] = 'CRISPY'
image.header['PIXSIZE'] = 3.76e-6  # pixel size in meters

# Save to FITS file
image.write('detector_image.fits')
print(f"Image saved with shape {image.data.shape}")

# Load from FITS
loaded = Image(filename='detector_image.fits')
print(f"Image loaded: {loaded.data.shape}")
print(f"Header keys: {list(loaded.header.keys())[:5]}")
```

### Wavelength Solution Files
The detector mapping stored in `lamsol.dat` is documented in the Sphinx docs as
`Wavelength Solution Files`. That page explains the column layout, coefficient
ordering, lenslet index convention, and the recommended APIs for converting a
given lenslet index and wavelength into detector `(x, y)` coordinates.

---

## Project Structure

```
crispy/
├── crispy/                  # Main package
│   ├── IFS.py                # Core simulation pipeline
│   ├── ETC.py                # Exposure time calculator
│   ├── unitTests.py           # Legacy test utilities
│   ├── configs/               # Instrument parameter sets
│   │   ├── WFIRST/
│   │   ├── PISCES/
│   │   ├── PISCES_original/
│   │   ├── DST2/
│   │   └── HCIFS/
│   ├── tools/                 # Analysis and processing tools
│   │   ├── wavecal.py          # Wavelength calibration
│   │   ├── locate_psflets.py   # Dispersion-solution fitting/diagnostics
│   │   ├── reduction.py        # Spectral extraction (lstsq, optimal)
│   │   ├── postprocessing.py    # Cube visualization and analysis
│   │   └── ...
│   ├── ReferenceFiles/          # Calibration data (PISCES, DST2)
│   └── SimResults/             # Simulation output directory
├── tests/                    # pytest test suite
│   ├── unit/                  # Unit tests (working + experimental)
│   └── integration/            # Integration tests
├── docs/                     # Sphinx documentation and notebooks
├── pyproject.toml            # Package metadata, dependencies, and pytest configuration
└── environment.yml           # Optional conda dev environment
```

---

## Development

### Running Notebooks
```bash
conda activate crispy
jupyter notebook
```
Example notebooks live in `docs/source/notebooks/`.

### Building Documentation
```bash
cd docs
make html
```

### Adding Tests
Tests are organized by category with descriptive markers:

```python
@pytest.mark.working       # known working tests
@pytest.mark.experimental  # experimental / known-broken features
@pytest.mark.slow          # long-running tests
@pytest.mark.requires_data # needs reference data
```

---

## Documentation

- **Full Documentation**: [https://mjrfringes.github.io/crispy/index.html](https://mjrfringes.github.io/crispy/index.html)
- **Wavelength Solution Format**: build the docs locally and open the `Wavelength Solution Files` page for `lamsol.dat` details
- **Developer Guide**: see `CLAUDE.md` for development workflow
- **Example Notebooks**: located in `docs/source/notebooks/`

---

## Contributors

- Maxime Rizzo
- Tim Brandt
- Neil Zimmerman
- Tyler Groff
- Prabal Saxena
- Mike McElwain
- Avi Mandell
- Evan Bray
- Lane Meier

**Institution:** NASA Goddard Space Flight Center

---

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

---

## Issues & Support

- **Bug Reports**: [GitHub Issues](https://github.com/mjrfringes/crispy/issues)
- **Feature Requests**: [GitHub Discussions](https://github.com/mjrfringes/crispy/discussions)
- **General Questions**: contact the development team

---

## Getting Started

1. **Install**: follow the installation instructions above
2. **Test**: run `python -m pytest -m smoke` to check your environment
3. **Learn**: check out the notebooks in `docs/source/notebooks/`
4. **Simulate**: start with the basic examples above
