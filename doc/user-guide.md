# MakeDiskPy User Guide

MakeDiskPy generates Gadget-HDF5 initial conditions for isolated disk galaxy simulations. Use the command line to run a model from JSON or the Python API to integrate generation and diagnostics into another script.

- [Requirements](#requirements)
- [Command-line usage](#command-line-usage)
- [Python API](#python-api)
- [Configuration reference](#configuration-reference)
- [HDF5 output](#hdf5-output)
- [Troubleshooting](#troubleshooting)

## Requirements

Both workflows require Python 3.10 or newer and the NumPy, SciPy, and h5py versions listed in the project’s `requirements.txt`. If your environment already has these dependencies, you can start immediately. Otherwise, run the following from the MakeDiskPy directory using the interpreter that will run the generator.

```sh
python -m pip install -r requirements.txt
```

## Command-line usage

The command line runs `MakeDiskPy.py` directly and requires no MakeDiskPy installation. Run these commands from the directory containing `MakeDiskPy.py`.

### Create a configuration

Save the following as `galaxy.json`. It uses a 160 km/s virial velocity, a gas disk at 10,000 K in the default `solve_z` mode, and 11,000 particles. Omitted fields use the script's defaults.

```json
{
  "v200": 160.0,
  "gas_temp": 10000.0,
  "n_gas": 2000,
  "n_halo": 5000,
  "n_disk": 3000,
  "n_bulge": 1000
}
```

### Generate the initial conditions

```sh
python MakeDiskPy.py --config galaxy.json --output galaxy_ic.hdf5 --seed 42
```

Check for `galaxy_ic.hdf5` and `galaxy_ic_info.txt` in the current directory. The terminal summary reports the reference virial mass and radius, realized total and enclosed masses, peak circular speed, minimum stellar and gas Toomre Q, and realized halo spin.

To obtain a JSON template with every setting, run `python MakeDiskPy.py --dump-default-config defaults.json`. Use `defaults.json` as a starting point for model variations. Running `python MakeDiskPy.py` with no arguments generates `isolated_galaxy_ic.hdf5` with the default 110,000 particles.

`--output` and `--seed` take precedence over `output_file` and `seed` in JSON. Relative paths resolve from your working directory. Create the destination directory before running. Use `--force` or set `overwrite` to `true` to replace existing initial conditions and summary files.

### Command reference

| Option | Behavior |
| --- | --- |
| `-h`, `--help` | Display command syntax and exit. |
| `-c FILE`, `--config FILE` | Read a JSON object whose keys are `GalaxyParams` field names. Keys are case-sensitive. |
| `-o FILE`, `--output FILE` | Override the output HDF5 path. |
| `--seed INTEGER` | Override the random seed. Use a nonnegative integer. |
| `-f`, `--force` | Allow replacement of the existing HDF5 or companion summary file. |
| `--dump-default-config FILE` | Write all default parameters to JSON and exit before generation. An existing file at this path is overwritten. |

## Python API

Python must be able to import `MakeDiskPy`. If your environment already provides an installed copy, import it directly. For this standalone release, put `MakeDiskPy.py` in the same folder as the script that imports it.

```text
my_project/
├── MakeDiskPy.py
└── run_galaxy.py
```

Save this example as `run_galaxy.py`. It uses the same model settings and seed as the JSON example.

```python
from MakeDiskPy import GalaxyParams, generate_isolated_galaxy

params = GalaxyParams(
    v200=160.0,
    gas_temp=10_000.0,
    n_gas=2_000,
    n_halo=5_000,
    n_disk=3_000,
    n_bulge=1_000,
    output_file="galaxy_api.hdf5",
    seed=42,
)
summary = generate_isolated_galaxy(params)
print(f"Virial radius = {summary['r200_kpc']:.2f} kpc")
radius_kpc = summary["R_grid"]
circular_speed_kms = summary["v_circ_midplane"]
```

Run `python run_galaxy.py` from `my_project`. The function writes `galaxy_api.hdf5`. The returned `R_grid` and `v_circ_midplane` arrays give the radii and corresponding midplane circular speeds.

### Return value

`generate_isolated_galaxy(params: GalaxyParams) -> dict` writes to `params.output_file`, writes a companion `*_info.txt`, and returns a dictionary of diagnostics.

| Keys | Meaning |
| --- | --- |
| `M200_1e10Msun`, `r200_kpc`, `v200_kms` | Reference virial mass in units of 10¹⁰ solar masses, virial radius in kpc, and virial velocity in km/s. |
| `M_tot_1e10Msun`, `M_enc_r200_1e10Msun`, `M_enc_r200_frac` | Realized particle mass over the full model and inside `r200`, along with the enclosed mass as a fraction of reference `M200`. |
| `R_grid`, `v_circ_midplane`, `v_circ_max_kms` | Radial grid in kpc, midplane circular speeds in km/s, and their maximum. |
| `Q_star_min`, `Q_gas_min`, `T_gas_med_K` | Minimum stellar and gas Toomre Q and median gas temperature in K. |
| `halo_lambda_actual`, `halo_spin_frac_eff` | Realized Peebles spin and effective streaming fraction. |
| `hydro_converged`, `hydro_n_iter`, `hydro_resid`, `hydro_resid_local` | Final `solve_z` convergence status, iteration count, and global and radial-column residuals. |
| `eddington_diag`, `bulge_eddington_diag` | Density reconstruction errors, fraction of negative distribution-function bins, and uniform speed fallback counts. |
| `components`, `info_file` | Realized counts and masses by component, and the path to the companion summary. |

## Configuration reference

JSON keys match the fields of `GalaxyParams`. The tables list every field with its stored default. Use `null` in JSON or `None` in Python for optional values. Use `--dump-default-config` for a machine-readable copy of the defaults.

### Gas thermodynamics

| Parameter | Default | Meaning |
| --- | --- | --- |
| `gas_vertical_mode` | `"solve_z"` | Selects [how the gas vertical structure is set](#gas-vertical-structure). |
| `gas_temp` | `10000.0` | Isothermal gas temperature in K for `solve_z` and `fixed`. |
| `gas_temp_min` | `100.0` | Temperature floor in K for `solve_temp`. |
| `gamma` | `1.6666666666666667` | Adiabatic index (5/3 by default). The code uses it to convert pressure per unit density to specific internal energy. Use a value greater than 1. |
| `mu` | `0.6` | Dimensionless mean molecular weight in units of the proton mass. Use a positive value consistent with the assumed gas composition and ionization state. |

The generator uses `P / ρ = c_iso² = k_B T / (mu × m_p)` and writes specific internal energy `u = c_iso² / (gamma − 1)` in (km/s)². At the same temperature, a larger `mu` gives lower pressure per unit density and lower specific internal energy. For example, doubling `mu` from 0.6 to 1.2 halves both quantities at fixed temperature and `gamma`.

### Gas vertical structure

| `gas_vertical_mode` | Behavior |
| --- | --- |
| `solve_z` (default) | Use `gas_temp` in K and iteratively solve for vertical density in hydrostatic equilibrium. |
| `solve_temp` | Prescribe the sech² scale height `z_0_gas` in kpc and integrate vertical hydrostatic equilibrium for pressure and internal energy. `gas_temp_min` sets the temperature floor in K. |
| `fixed` | Prescribe both `z_0_gas` in kpc and the isothermal `gas_temp` in K. |

In `solve_z`, changing `mu` changes the pressure support and the density profile the solver obtains. In `solve_temp`, the prescribed density is held fixed. The hydrostatic integration determines `P / ρ` where the floor is inactive, while `mu` controls the conversion to the reported temperature and the conversion of `gas_temp_min` to a floor in `P / ρ`. In `fixed`, the prescribed density stays fixed and `mu` changes the assigned internal energy. See [how the gas solver works](how-it-works.md#solve-the-gas-structure-and-rotation).

### Virial scale and halo

| Parameter | Default | Meaning |
| --- | --- | --- |
| `M200` | `null` | Reference virial mass in units of 10¹⁰ solar masses. Takes precedence when supplied. |
| `v200` | `160.0` | Virial circular velocity in km/s when `M200` is omitted. |
| `c` | `12.0` | NFW concentration at the virial radius, also used for the NFW-matched Hernquist halo. |
| `redshift` | `0.0` | Redshift at which the code evaluates the Hubble parameter for virial scaling. |
| `h` | `0.7` | Present-day Hubble parameter in units of 100 km/s/Mpc. |
| `omega_m` | `0.3` | Matter density parameter for the Hubble calculation. |
| `omega_l` | `0.7` | Dark energy density parameter for the Hubble calculation. |
| `halo_profile` | `"hernquist"` | Halo density model, either `hernquist` or `nfw`. |
| `nfw_mass_norm` | `"r200"` | For an NFW halo, use `r200` to fix the enclosed dark matter mass or `total` to fix the full truncated dark matter mass. |
| `halo_vel_method` | `"eddington"` | Halo velocity method, either `eddington` or `jeans`. |
| `halo_lambda` | `null` | Target signed Peebles spin parameter. Leave `halo_spin_frac` at zero when specifying it. |
| `halo_spin_frac` | `0.0` | Signed streaming setting in `[-1, 1]` when `halo_lambda` is omitted. |

The dark matter budget is reference `M200` minus the model's disk, bulge, and black hole masses. The Hernquist halo and NFW `total` mode assign that budget to the full halo. NFW `r200` assigns it to the dark matter inside `r200`, so the outer halo adds to the total particle mass. The measured mass inside `r200` also depends on how much of each baryonic component lies inside it.

### Component masses and geometry

| Parameter | Default | Meaning |
| --- | --- | --- |
| `m_d` | `0.041` | Total disk mass as a fraction of `M200`. |
| `f_gas` | `0.2` | Gas mass as a fraction of the total disk mass. |
| `m_b` | `0.0136` | Bulge mass as a fraction of `M200`. |
| `m_bh` | `0.0` | Black hole mass as a fraction of `M200`. A positive value adds one central particle. |
| `r_d` | `3.5` | Stellar disk radial scale length in kpc. |
| `r_gas` | `null` | Gas disk radial scale length in kpc. Defaults to `r_d`. |
| `z_0` | `0.7` | Stellar disk vertical scale height in kpc. |
| `z_0_gas` | `null` | Prescribed gas vertical scale height in kpc for `solve_temp` and `fixed`. Defaults to `0.1 × r_gas`. |
| `b_scale` | `0.7` | Bulge Hernquist scale length in kpc. |
| `r_cut_star` | `null` | Stellar disk radial cutoff in kpc. Defaults to `10 × r_d`. |
| `r_cut_gas` | `null` | Gas disk radial cutoff in kpc. Defaults to `10 × r_gas`. |

### Kinematics and numerical resolution

| Parameter | Default | Meaning |
| --- | --- | --- |
| `f_R` | `1.0` | Baseline ratio of radial to vertical stellar disk velocity variance, `σ_R² / σ_z²`. |
| `Q_lim` | `1.5` | Sets the centrally tapered stellar Toomre Q floor. Set to zero to disable it. |
| `v_esc_frac` | `0.95` | Speed cap as a fraction of local escape speed for gas rotation and bounded Gaussian velocity sampling. |
| `n_gas` | `null` | Gas disk particle count. Falls back to 20,000. |
| `n_halo` | `null` | Dark matter halo particle count. Falls back to 50,000. |
| `n_disk` | `null` | Stellar disk particle count. Falls back to 30,000. |
| `n_bulge` | `null` | Stellar bulge particle count. Falls back to 10,000. |
| `m_part_gas` | `null` | Target gas particle mass in units of 10¹⁰ solar masses. |
| `m_part_halo` | `null` | Target dark matter particle mass in units of 10¹⁰ solar masses. |
| `m_part_disk` | `null` | Target stellar disk particle mass in units of 10¹⁰ solar masses. |
| `m_part_bulge` | `null` | Target stellar bulge particle mass in units of 10¹⁰ solar masses. |
| `n_R_grid` | `96` | Radial grid resolution. |
| `n_z_grid` | `64` | Vertical grid resolution. |
| `n_hydro_iter` | `null` | Maximum number of hydrostatic iterations in `solve_z`. The automatic limit is 200. |
| `hydro_tol` | `0.001` | Tolerance for both the global and radial-column density residuals in `solve_z`. |
| `strict_convergence` | `false` | Raise an error before writing outputs when `solve_z` fails the final residual check. |

For each component, supply at most one of `n_*` and `m_part_*`. The generator rounds the component mass divided by the target particle mass to a particle count, with a minimum of one for a positive-mass component. The actual particle mass is the component mass divided by that count. If both settings are omitted, the fallback count applies to a positive-mass component. To remove the gas disk, set `f_gas` to zero. To remove the bulge, set `m_b` to zero.

### Output and optional particle fields

| Parameter | Default | Meaning |
| --- | --- | --- |
| `gas_metallicity` | `null` | Absolute metal mass fraction written to the gas particles when supplied. |
| `star_metallicity` | `null` | Absolute metal mass fraction written to the stellar disk and bulge particles when supplied. |
| `write_smoothing_length` | `true` | Writes the initial gas `SmoothingLength` estimate. |
| `n_des_ngb` | `32.0` | Target neighbor count used to estimate the initial gas smoothing length. |
| `output_file` | `"isolated_galaxy_ic.hdf5"` | Destination HDF5 path. |
| `overwrite` | `false` | Allow replacement of an existing HDF5 or companion summary. |
| `double_precision` | `false` | Writes floating-point particle datasets in 64-bit precision when enabled. |
| `long_ids` | `false` | Forces 64-bit particle IDs. The writer also uses 64-bit IDs when the total particle count reaches 2³¹. |
| `seed` | `42` | Nonnegative integer random seed. To reproduce a run, record the resolved parameters, seed, script version, and dependency versions. |

## HDF5 output

The generator writes one Gadget-HDF5 file (`ICFormat = 3`) containing a `Header` group and the particle groups present in the model. The companion `*_info.txt` records the setup and diagnostics. The HDF5 file is published first, so check both outputs if a run reports a write error. The writer uses Gadget-2/3 header attributes. GIZMO read-in has been verified by the project. Direct GADGET-4 HDF5 read-in has yet to be tested.

| Group | Component |
| --- | --- |
| `PartType0` | Gas disk |
| `PartType1` | Dark matter halo |
| `PartType2` | Stellar disk |
| `PartType3` | Stellar bulge |
| `PartType5` | Central black hole |

Each particle group has `Coordinates` and `Velocities` with shape `(N, 3)`, plus `Masses` and `ParticleIDs` with shape `(N,)`. Gas also has `InternalEnergy` and, when `write_smoothing_length` is enabled, `SmoothingLength`. The metallicity settings add `Metallicity` to the corresponding gas or stellar groups. Floating-point datasets use 32-bit values by default. Set `double_precision` to use 64-bit values and `long_ids` to explicitly request 64-bit particle IDs.

| Quantity | Physical unit | Gadget setting |
| --- | --- | --- |
| Length | kpc | `UnitLength_in_cm = 3.085678e21` |
| Mass | 10¹⁰ solar masses | `UnitMass_in_g = 1.989e43` |
| Velocity | km/s | `UnitVelocity_in_cm_per_s = 1.0e5` |
| Specific internal energy | (km/s)² | Derived from the velocity unit |

Use physical units for isolated, non-comoving runs.

### Inspect a generated file

Save this example as `inspect_ic.py` and run `python inspect_ic.py` from the directory containing the command-line output. Change the filename to `galaxy_api.hdf5` to inspect the API output.

```python
import h5py

with h5py.File("galaxy_ic.hdf5", "r") as ic:
    for group in ic:
        if group.startswith("PartType"):
            print(group, ic[group]["ParticleIDs"].shape[0])
```

For the examples in this guide, expect `PartType0` (gas) to contain 2,000 particles, `PartType1` (halo) 5,000, `PartType2` (stellar disk) 3,000, and `PartType3` (bulge) 1,000. Compare these counts with the configuration before passing the file to your simulation.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `ModuleNotFoundError` names NumPy, SciPy, or h5py | Install the dependencies with the same interpreter you use to run the script. |
| `ModuleNotFoundError` names `MakeDiskPy` | For the standalone API workflow, check that `MakeDiskPy.py` is beside your script and that the import uses the same capitalization. |
| The CLI reports an unknown parameter | Check the spelling and capitalization of the JSON key against the template from `--dump-default-config`. |
| The output path fails | Check that the parent directory exists and is writable. |
| An output file already exists | Choose a different path or explicitly allow replacement using `--force` or `overwrite`. |
| `solve_z` reports that hydrostatic equilibrium did not converge | Review the global and local residuals. Increase `n_hydro_iter` if the solver needs more iterations. A warning leaves the last iterate in the output. Use `strict_convergence` to stop generation on failure. |
