# How It Works

MakeDiskPy builds a smooth model of an isolated disk galaxy, computes its gravitational field and equilibrium quantities on grids, and then samples particles. Computing the field before sampling lets the model account for the other components when assigning a particle's velocity or internal energy.

```text
Model parameters
  → Virial scale and component masses
  → Gravitational potential and gas structure
  → Velocity moments and distribution functions
  → Particle sampling and recentering
  → Gadget-HDF5 output and diagnostics
```

## Set the virial scale and component masses

The generator evaluates the Hubble parameter at the configured `redshift`. It uses `M200` if supplied and `v200` otherwise to determine the reference virial mass, radius, and circular velocity. These satisfy `v200 = 10 H(z) r200` and `v200² = G M200 / r200`. Redshift enters the virial scaling, and the output represents an isolated system in physical, non-comoving units.

The disk receives a fraction `m_d` of the virial mass, and `f_gas` divides that disk mass between gas and stars. The bulge and optional black hole receive fractions `m_b` and `m_bh` of the virial mass. The dark matter halo receives the remaining mass.

| Component | Density model |
| --- | --- |
| Dark matter halo | A truncated Hernquist profile matched to the inner NFW density, or an NFW profile with a complementary error-function taper. See [mass normalization](user-guide.md#virial-scale-and-halo). |
| Stellar bulge | A truncated spherical Hernquist profile. |
| Stellar disk | A radially truncated exponential multiplied by a vertical `sech²(z / z_0)` profile. |
| Gas disk | A truncated exponential surface density with its own scale length and cutoff. The vertical density depends on `gas_vertical_mode`. |
| Central black hole | A central point mass when `m_bh` is positive. The potential evaluation uses a small radius floor. |

## Compute the gravitational field

The code combines the spherical component potentials with the stellar and gas disk potentials on a logarithmically spaced cylindrical grid in radius `R` and height `z`. The model is axisymmetric and symmetric about the midplane. Each disk cell is represented by a circular ring and its reflection across the midplane. The ring kernel uses a complete elliptic integral and a softening length equal to one quarter of the source cell diagonal, `0.25 × sqrt(ΔR² + Δz²)`. This keeps the radial cell width in the softening scale when the vertical cells are thin. Rings below a relative mass threshold are skipped.

The final potential includes gas self-gravity. A bicubic spline provides the radial and vertical derivatives used for forces, circular speed, and epicyclic frequency. The code also computes a one-dimensional potential for Eddington inversion by averaging the disk contribution over angles and adding the spherical component potentials.

## Solve the gas structure and rotation

The vertical hydrostatic equation is `dP/dz = −ρ ∂Φ/∂z`, where `P` is pressure, `ρ` is gas density, and `Φ` is the total potential. The gas mode determines which quantity the code computes.

The isothermal pressure per unit density scales with `T / mu`. At a fixed temperature, increasing the mean molecular weight `mu` lowers the pressure support and the specific internal energy at fixed `gamma`. See [gas thermodynamics](user-guide.md#gas-thermodynamics) for the conversion and the role of `mu` in each mode.

| Mode | Computation |
| --- | --- |
| `solve_z` | At fixed temperature, compute the vertical density from the potential difference and normalize each column to its target surface density. Iterate with gas self-gravity, using a cached ring kernel when available. Recompute the full potential in float64 and continue iterating if needed. Both the global and radial-column residuals must fall below `hydro_tol` for convergence. |
| `solve_temp` | At fixed `sech²` density, integrate the hydrostatic equation downward from the top of the grid. Obtain specific internal energy from `P / ρ` and `gamma`, with a temperature floor. |
| `fixed` | Use the prescribed `sech²` density and isothermal temperature directly. |

In the two hydrostatic modes, the azimuthal speed accounts for the radial pressure gradient and gravity. The pressure derivative uses populated radial cells inside the gas disk. Near the edge, the code evaluates gravity at the particle position and takes the pressure term from the populated grid. In `fixed`, the code starts from the circular speed set by gravity. Gas particles start with zero radial and vertical velocity in all three modes.

## Compute collisionless velocities

**Halo and bulge.** The default halo method and the bulge method use Eddington inversion. The code numerically recovers an isotropic distribution function `f(E)` from each component's density in the spherically averaged total potential. At a given radius it samples a speed from a distribution proportional to `v² f(E)` and draws a direction uniformly on the sphere. The spherical approximation includes the angularly averaged gravity of the flattened disks. The alternative `jeans` halo method draws bounded Gaussian velocities from cylindrical Jeans moments.

**Halo rotation.** For Eddington samples, the code can reverse the azimuthal velocity of selected particles to introduce streaming while preserving their speeds. The Jeans method also uses this reversal for a target `halo_lambda`. When the Jeans method uses `halo_spin_frac`, the code sets the mean azimuthal streaming during the velocity draw. Finite sampling can produce a realized spin different from the requested value.

**Stellar disk.** The vertical Jeans equation sets the vertical dispersion. The code uses `f_R` to set the baseline radial dispersion, applies a centrally tapered Toomre Q floor when `Q_lim` is positive, and uses the epicyclic approximation for the azimuthal dispersion. The radial Jeans balance sets the mean azimuthal speed, including asymmetric drift. The code draws velocities from local Gaussian distributions and limits their speed using `v_esc_frac`.

## Sample and write particles

The configured `seed` initializes the random generator. Spherical positions are drawn from enclosed-mass profiles. Disk radii are drawn from the truncated exponential surface density with uniform azimuth. In `solve_z`, a gas particle's height is drawn from the solved density in its radial bin. With a prescribed `sech²` profile, the code draws the height from that profile directly.

Particles have equal mass within each component. The code interpolates local fields as needed and stores Cartesian positions and velocities. It recenters each extended component with more than one particle by subtracting its center-of-mass position and velocity. The optional central black hole is placed at rest at the origin.

The HDF5 writer assigns sequential IDs across particle groups and replaces the destination after writing the temporary file successfully. See [HDF5 output](user-guide.md#hdf5-output) for the dataset layout and units.

## Interpret the diagnostics

| Diagnostic | Interpretation |
| --- | --- |
| `hydro_resid`, `hydro_resid_local` | Final `solve_z` residuals evaluated with the full-grid potential. The global residual normalizes the maximum density change by the grid's peak density. The local residual takes the maximum over active radial columns after normalizing each by its own peak density. |
| `eddington_diag`, `bulge_eddington_diag` | Particle-weighted density reconstruction errors for the velocity-table rows used during sampling. The summaries also report the fraction of energy bins clipped from negative values and the number of particles that used uniform speed fallback. |
| `Q_star_min`, `Q_gas_min` | Minimum modeled Toomre Q over the interior radial ranges used for each disk. These values describe local stability. |
| `v_circ_midplane` | Circular speed derived from the radial potential gradient at the grid height nearest the midplane. Gas and stellar streaming speeds also depend on pressure or velocity dispersion. |

Grid resolution, numerical truncation, and finite sampling affect the initial conditions. An isolated evolution test can reveal how a specific realization's density profiles, disk thickness, and velocity dispersions change over time.

### Grid refinement example

This generator-level check uses `r_cut_gas = 7.0` kpc, `seed = 42`, `strict_convergence = true`, 20,000 gas particles, and 1,000 particles each for the halo, stellar disk, and bulge. Other model parameters use their defaults. Keep the model fixed and vary `n_R_grid` and `n_z_grid`.

| Grid | Half-column mass height near 5 kpc | Median gas azimuthal speed divided by circular speed at 6.8–7.0 kpc |
| --- | ---: | ---: |
| 48 × 32 | 72.8 pc | 100.1% |
| 96 × 64 | 66.7 pc | 99.6% |
| 144 × 96 | 64.6 pc | 99.5% |
| 192 × 128 | 63.6 pc | 99.5% |

The half-column height encloses half the gas surface density about the midplane and was measured directly from the solved density at the radial grid center nearest 5 kpc. The two finest grids differ by about 1.5% in this height. The mean gas specific angular momentum varies by about 0.3% across the four resolutions. Use the same comparison for the quantities and radial range relevant to your model.
