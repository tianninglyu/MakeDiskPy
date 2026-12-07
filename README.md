# MakeDiskPy

MakeDiskPy generates particle initial conditions for isolated, axisymmetric disk galaxy simulations. It models a dark matter halo, a stellar disk, a gas disk, a stellar bulge, and an optional central black hole. It writes a Gadget-HDF5 initial conditions file (`ICFormat = 3`) with Gadget-2/3 header attributes and a companion `*_info.txt` summary.

For worked examples, configuration details, and troubleshooting, see the [User Guide](doc/user-guide.md).

## Build the documentation

From the project directory, install the documentation dependency and build the static site. The generated files are written to `site/`.

```sh
python -m pip install -r requirements-docs.txt
python -m mkdocs build --strict
```

To preview the site locally, run `python -m mkdocs serve` and open <http://127.0.0.1:8000/>.

## Requirements

Both usage modes require Python 3.10 or newer and NumPy, SciPy, and h5py. If your Python environment already satisfies [requirements.txt](requirements.txt), you can use it as is. To install the dependencies, run this command from the project directory using the same Python interpreter you will use to run MakeDiskPy.

```sh
python -m pip install -r requirements.txt
```

## Command line with JSON

Run `MakeDiskPy.py` directly from the terminal. This mode requires only the script and an environment with the dependencies above. There is no MakeDiskPy package to install.

Run without a configuration file to generate `isolated_galaxy_ic.hdf5` in the current directory. The default model contains 20,000 gas, 50,000 halo, 30,000 stellar disk, and 10,000 bulge particles.

```sh
python MakeDiskPy.py
```

To customize the model, export the default settings to `galaxy.json`.

```sh
python MakeDiskPy.py --dump-default-config galaxy.json
```

Edit `galaxy.json`, then pass it to `--config`.

```sh
python MakeDiskPy.py --config galaxy.json --output custom_ic.hdf5 --seed 42
```

You can also write a JSON file containing only the fields you want to change. Omitted fields use their defaults. `--output` and `--seed` override `output_file` and `seed` from JSON. Relative paths are resolved from the directory where you run the command. Create the output directory before running. To replace existing output files, pass `--force` or set `overwrite` to `true` in JSON. Run `python MakeDiskPy.py --help` to list the command-line options.

## Python API

To use MakeDiskPy inside your own Python script, the module must be importable by that script's interpreter. You can import an installed copy if your environment provides one. This repository ships a standalone `MakeDiskPy.py` file, so you can also copy it into the same folder as your script.

```text
my_project/
├── MakeDiskPy.py
└── run_galaxy.py
```

Save this example as `run_galaxy.py`.

```python
from MakeDiskPy import GalaxyParams, generate_isolated_galaxy

params = GalaxyParams(output_file="galaxy.hdf5", seed=42)
summary = generate_isolated_galaxy(params)
radius_kpc = summary["R_grid"]
circular_speed_kms = summary["v_circ_midplane"]
```

From `my_project`, run `python run_galaxy.py`. The function writes `galaxy.hdf5` and returns diagnostics, including the midplane circular velocity curve.

## Model parameters

| Parameters | Purpose |
| --- | --- |
| `M200`, `v200`, `c` | Reference virial mass in units of 10¹⁰ solar masses, virial circular velocity in km/s, and halo concentration. `M200` takes precedence when supplied. |
| `halo_profile`, `halo_vel_method` | Use an NFW-matched Hernquist halo (`hernquist`, default) or a smoothly truncated NFW halo (`nfw`). Halo velocities use isotropic Eddington inversion (`eddington`, default) or the Jeans approximation (`jeans`). |
| `nfw_mass_norm` | For NFW halos, `r200` (default) fixes the dark matter mass inside `r200`. `total` fixes the integrated mass of the truncated halo. |
| `halo_lambda`, `halo_spin_frac` | Set a signed Peebles spin parameter or a signed prograde streaming fraction in `[-1, 1]`. Use at most one. |
| `m_d`, `f_gas`, `m_b`, `m_bh` | Disk, bulge, and black hole masses are fractions of `M200`. `f_gas` is the gas fraction of the disk mass. |
| `r_d`, `r_gas`, `z_0`, `z_0_gas` | Radial scale lengths and vertical scale heights in kpc. `r_gas` defaults to `r_d`. |
| `n_*`, `m_part_*` | For each component, specify either a particle count or a target particle mass in units of 10¹⁰ solar masses. Omit both to use the default count for that component. |
| `Q_lim` | Minimum stellar Toomre Q used to set the disk velocity dispersion. Set to `0` to disable the floor. |
| `n_R_grid`, `n_z_grid` | Radial and vertical grid resolutions for the potential and Jeans calculations. |

The stellar disk has a truncated exponential radial profile and a sech² vertical profile. The gas disk has a separately configurable radial scale length and cutoff (`r_cut_gas`) and supports three vertical models.

| `gas_vertical_mode` | Vertical structure |
| --- | --- |
| `solve_z` (default) | Fix the isothermal `gas_temp` in K and iteratively solve for the vertical density in hydrostatic equilibrium. |
| `solve_temp` | Fix the sech² scale height and integrate vertical hydrostatic equilibrium to obtain pressure and internal energy, subject to `gas_temp_min`. |
| `fixed` | Prescribe a sech² scale height and an isothermal `gas_temp`. |

The terminal and companion summaries distinguish reference `M200` from the total particle mass and the realized mass inside `r200`. For `solve_z`, set `strict_convergence` to `true` to stop generation when the final residual exceeds the tolerance.

## HDF5 output

The file contains a `Header` group and groups for the components present in the model.

| Group | Component |
| --- | --- |
| `PartType0` | Gas disk |
| `PartType1` | Dark matter halo |
| `PartType2` | Stellar disk |
| `PartType3` | Stellar bulge |
| `PartType5` | Central black hole |

Each particle group contains `Coordinates`, `Velocities`, `Masses`, and `ParticleIDs`. Gas particles also carry `InternalEnergy` and, by default, `SmoothingLength`. Gas and stellar metallicities are optional and use absolute metal mass fractions.

Use physical, non-comoving units with the following Gadget unit settings. Internal energy is in (km/s)².

| Setting | Value | Physical unit |
| --- | ---: | --- |
| `UnitLength_in_cm` | `3.085678e21` | 1 kpc |
| `UnitMass_in_g` | `1.989e43` | 10¹⁰ solar masses |
| `UnitVelocity_in_cm_per_s` | `1.0e5` | 1 km/s |
