"""
MakeDiskPy: Hybrid Axisymmetric Isolated Disk Galaxy Initial Conditions Generator
Output format: Gadget-HDF5 (ICFormat = 3), compatible with Gadget-2/3/4 and GIZMO.

Methodology
-----------
- Spherical components (dark matter halo and stellar bulge):
    Exact isotropic Eddington inversion f(E) in the spherically averaged total
    potential (cf. Kazantzidis et al. 2004), supporting both Hernquist profiles
    matched to NFW inner densities (Springel, Di Matteo & Hernquist 2005) and
    smoothly truncated NFW profiles (Springel & White 1999). Halo rotation can
    be specified directly via the Peebles (1969) spin parameter lambda_P or via
    a prograde streaming fraction using Lynden-Bell tangential velocity reversal.
- Stellar disk:
    Truncated exponential-sech^2 profile with cylindrical Jeans vertical
    dispersion, epicyclic azimuthal dispersion, bounded asymmetric drift, and
    an optional Toomre Q stability floor (cf. Hernquist 1993; Springel et al. 2005).
- Gaseous disk:
    Independent radial scale length and truncation radius with three vertical
    structure modes:
      1. "solve_z"    : fixed isothermal temperature; iteratively solves vertical
                        hydrostatic equilibrium for rho_gas(R, z) at fixed Sigma_gas(R).
      2. "solve_temp" : fixed sech^2 scale height z_0_gas; integrates vertical
                        hydrostatic equilibrium for P(R, z) and InternalEnergy u(R, z).
      3. "fixed"      : fixed temperature and sech^2 scale height (no vertical HSE).
- Gravitational potential:
    Exact truncated spherical potentials combined with axisymmetric circular-ring
    potentials (complete elliptic integral of the first kind) on a logarithmic
    (R, z) grid, accelerated with source-ring pruning and cached Green's-matrix
    evaluation during hydrostatic iterations, and differentiated via bicubic splines.

Unit System (Standard Gadget Units)
-----------------------------------
- Length   : 1.0 kpc      (UnitLength_in_cm         = 3.085678e21)
- Mass     : 1.0e10 Msun  (UnitMass_in_g            = 1.989e43)
- Velocity : 1.0 km/s     (UnitVelocity_in_cm_per_s = 1.0e5)
"""

from dataclasses import asdict, dataclass, fields
from math import isfinite
from numbers import Integral, Real
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import warnings

import h5py
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.special import ellipk

# Physical constants in standard Gadget units (kpc, 1e10 Msun, km/s)
G_GADGET = 43007.1          # kpc (km/s)^2 / (1e10 Msun)
H0_GADGET = 0.1             # 100 h km/s/Mpc = 0.1 h km/s/kpc
K_B_CGS = 1.380649e-16      # erg / K
M_P_CGS = 1.6726219e-24     # g


@dataclass
class GalaxyParams:
    """Configuration parameters for an isolated axisymmetric disk galaxy IC."""

    # Virial and cosmological parameters (specify EITHER M200 [1e10 Msun] OR v200 [km/s])
    M200: float | None = None         # Virial mass [1e10 Msun]; overrides v200 if set
    v200: float = 160.0               # Virial circular velocity [km/s] (used if M200 is None)
    c: float = 12.0                   # NFW concentration parameter c200
    redshift: float = 0.0             # Formation redshift z (sets H(z) for r200 and v200)
    h: float = 0.7                    # Dimensionless Hubble parameter H0 / (100 km/s/Mpc)
    omega_m: float = 0.3              # Matter density parameter (for H(z))
    omega_l: float = 0.7              # Dark energy density parameter (for H(z))

    # Dark matter halo model and rotation
    halo_profile: str = "hernquist"   # "hernquist" (NFW-matched) or "nfw" (smoothly truncated)
    halo_vel_method: str = "eddington"  # "eddington" (exact f(E), recommended) or "jeans"
    halo_lambda: float | None = None  # Target Peebles (1969) spin lambda_P (signed; mutually exclusive with halo_spin_frac)
    halo_spin_frac: float = 0.0       # Net prograde fraction in [-1, 1] (used if halo_lambda is None)

    # Component mass fractions (relative to M200)
    m_d: float = 0.041                # Total disk mass fraction (stars + gas)
    f_gas: float = 0.2                # Gas mass fraction of the disk (M_gas / M_d)
    m_b: float = 0.0136               # Stellar bulge mass fraction
    m_bh: float = 0.0                 # Optional central black hole mass fraction

    # Structural scale lengths and radial cutoffs [kpc]
    r_d: float = 3.5                  # Stellar disk exponential scale length
    r_gas: float | None = None        # Gas disk exponential scale length (defaults to r_d)
    z_0: float = 0.7                  # Stellar disk sech^2 vertical scale height
    z_0_gas: float | None = None      # Gas sech^2 scale height (used in "solve_temp" and "fixed")
    b_scale: float = 0.7              # Bulge Hernquist scale length
    r_cut_star: float | None = None   # Stellar disk radial cutoff (default: 10 * r_d)
    r_cut_gas: float | None = None    # Gas disk radial cutoff (default: 10 * r_gas)

    # Collisionless kinematics and stability
    f_R: float = 1.0                  # Baseline sigma_R^2 / sigma_z^2 for the stellar disk
    Q_lim: float = 1.5                # Minimum stellar Toomre Q enforced (0 disables)
    v_esc_frac: float = 0.95          # Upper speed cap as fraction of local escape velocity

    # Gas vertical structure and thermodynamics
    gas_vertical_mode: str = "solve_z"  # "solve_z", "solve_temp", or "fixed"
    gas_temp: float = 1.0e4           # Gas temperature [K] (used in "solve_z" and "fixed")
    gas_temp_min: float = 100.0       # Floor temperature [K] in "solve_temp" at large |z|
    gamma: float = 5.0 / 3.0          # Adiabatic index
    mu: float = 0.6                   # Mean molecular weight

    # Optional chemistry and SPH fields (absolute metal mass fraction Z, not Z_sun)
    gas_metallicity: float | None = None
    star_metallicity: float | None = None
    write_smoothing_length: bool = True
    n_des_ngb: float = 32.0           # Target neighbor count for initial SmoothingLength estimate

    # Particle counts
    n_gas: int = 20000
    n_halo: int = 50000
    n_disk: int = 30000
    n_bulge: int = 10000

    # Potential and Jeans grid resolution
    n_R_grid: int = 96
    n_z_grid: int = 64
    n_hydro_iter: int = 10
    hydro_tol: float = 1e-3

    # Output options
    output_file: str = "isolated_galaxy_ic.hdf5"
    double_precision: bool = False
    long_ids: bool = False
    seed: int = 42


# -----------------------------------------------------------------------------
# Cosmology, Thermodynamics, and Analytical Profile Utilities
# -----------------------------------------------------------------------------

def hubble_at_z(h: float, z: float, omega_m: float, omega_l: float) -> float:
    """Return the Hubble parameter H(z) in Gadget units [km/s/kpc]."""
    ez = np.sqrt(omega_m * (1.0 + z) ** 3 + omega_l)
    return H0_GADGET * h * ez


def temp_to_cs2(temp_k: float | np.ndarray, mu: float) -> float | np.ndarray:
    """Convert temperature [K] to isothermal sound speed squared [(km/s)^2]."""
    return (K_B_CGS * temp_k / (mu * M_P_CGS)) / 1.0e10


def cs2_to_temp(cs2: float | np.ndarray, mu: float) -> float | np.ndarray:
    """Convert isothermal sound speed squared [(km/s)^2] to temperature [K]."""
    return (cs2 * 1.0e10) * (mu * M_P_CGS) / K_B_CGS


def hernquist_scale_length(r200: float, c: float) -> float:
    """Compute Hernquist scale length matching inner NFW density (Springel et al. 2005, Eq. 2)."""
    r_s = r200 / c
    return r_s * np.sqrt(2.0 * (np.log(1.0 + c) - c / (1.0 + c)))


def truncated_hernquist_mass_fraction(r_max: float, a: float) -> float:
    """Return enclosed mass fraction M(<r_max) / M_inf of a Hernquist sphere."""
    return float((r_max / (r_max + a)) ** 2)


def truncated_hernquist_density(r: np.ndarray, M: float, a: float, r_max: float) -> np.ndarray:
    """
    3D density of a Hernquist sphere truncated at r_max and normalized so that
    the enclosed mass within r <= r_max equals M exactly.
    """
    if M <= 0.0:
        return np.zeros_like(r, dtype=np.float64)
    M_eff = M / truncated_hernquist_mass_fraction(r_max, a)
    r_safe = np.maximum(r, 1e-6)
    rho = (M_eff / (2.0 * np.pi)) * a / (r_safe * (r_safe + a) ** 3)
    return np.where(r <= r_max, rho, 0.0)


def truncated_hernquist_potential(r: np.ndarray, M: float, a: float, r_max: float) -> np.ndarray:
    """
    Exact gravitational potential of a Hernquist sphere truncated at r_max with
    total enclosed mass M (continuous in both Phi and dPhi/dr at r = r_max).
    """
    if M <= 0.0:
        return np.zeros_like(r, dtype=np.float64)
    M_eff = M / truncated_hernquist_mass_fraction(r_max, a)
    r_arr = np.asarray(r, dtype=np.float64)
    r_safe = np.maximum(r_arr, 1e-12)
    phi_in = -G_GADGET * M_eff / (r_arr + a) + G_GADGET * M_eff / (r_max + a) - G_GADGET * M / r_max
    phi_out = -G_GADGET * M / r_safe
    return np.where(r_arr <= r_max, phi_in, phi_out)


class SphericalHalo:
    """
    Spherical dark matter halo supporting:
      - "hernquist": NFW-matched Hernquist sphere with large outer cutoff
        (r_max = max(200 * a, 10 * r200), >99% enclosed mass) and exact
        self-consistent truncated density and potential.
      - "nfw": NFW profile inside r200 with smooth exponential taper beyond
        r200 (Springel & White 1999), tabulated to high precision.
    """

    def __init__(self, profile: str, M_dm: float, r200: float, c: float):
        self.profile = profile.lower()
        self.M_dm = M_dm
        self.r200 = r200
        self.c = c
        self.r_s = r200 / c

        if self.profile == "hernquist":
            self.a = hernquist_scale_length(r200, c)
            self.r_max = max(200.0 * self.a, 10.0 * r200)
        elif self.profile == "nfw":
            self.a = self.r_s
            self.r_decay = 0.1 * r200
            self.r_max = r200 + 8.0 * self.r_decay
            self._init_nfw_tables()
        else:
            raise ValueError(f"Unsupported halo_profile: {profile!r}")

    def _init_nfw_tables(self) -> None:
        """Tabulate truncated NFW density, enclosed mass, and potential on a 1D grid."""
        r = np.concatenate(([0.0], np.geomspace(1e-5 * self.r_s, self.r_max, 4096)))
        x = r / self.r_s
        x_safe = np.maximum(x, 1e-12)
        rho_raw = 1.0 / (x_safe * (1.0 + x_safe) ** 2)

        x200 = self.c
        eps_slope = -(1.0 + 3.0 * x200) / (1.0 + x200) + self.r200 / self.r_decay
        outer = r > self.r200
        if np.any(outer):
            rho_200 = 1.0 / (x200 * (1.0 + x200) ** 2)
            rho_raw[outer] = (
                rho_200
                * (r[outer] / self.r200) ** eps_slope
                * np.exp(-(r[outer] - self.r200) / self.r_decay)
            )
        rho_raw[0] = rho_raw[1]

        dM = 4.0 * np.pi * (0.5 * (r[:-1] + r[1:])) ** 2 * 0.5 * (rho_raw[:-1] + rho_raw[1:]) * np.diff(r)
        M_enc = np.concatenate(([0.0], np.cumsum(dM)))
        scale = self.M_dm / M_enc[-1]
        self._r_tab = r
        self._rho_tab = rho_raw * scale
        self._M_tab = M_enc * scale
        self._cdf_tab = self._M_tab / self._M_tab[-1]

        r_safe = np.maximum(r, 1e-12)
        integrand = 4.0 * np.pi * r * self._rho_tab
        dr = np.diff(r)
        trap = 0.5 * (integrand[:-1] + integrand[1:]) * dr
        outer_int = np.zeros_like(r)
        outer_int[:-1] = np.cumsum(trap[::-1])[::-1]
        self._phi_tab = -G_GADGET * (self._M_tab / r_safe + outer_int)
        self._phi_tab[0] = -G_GADGET * outer_int[0]

    def density(self, r: np.ndarray) -> np.ndarray:
        """Return 3D dark matter density [1e10 Msun / kpc^3] at radius r [kpc]."""
        if self.profile == "hernquist":
            return truncated_hernquist_density(r, self.M_dm, self.a, self.r_max)
        return np.interp(np.maximum(r, 1e-6), self._r_tab, self._rho_tab, right=0.0)

    def potential(self, r: np.ndarray) -> np.ndarray:
        """Return dark matter gravitational potential [(km/s)^2] at radius r [kpc]."""
        if self.profile == "hernquist":
            return truncated_hernquist_potential(r, self.M_dm, self.a, self.r_max)
        r_arr = np.asarray(r, dtype=np.float64)
        phi = np.interp(r_arr, self._r_tab, self._phi_tab)
        beyond = r_arr > self._r_tab[-1]
        if np.any(beyond):
            phi[beyond] = -G_GADGET * self.M_dm / r_arr[beyond]
        return phi

    def sample_positions(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Sample n 3D Cartesian positions [kpc] from the truncated halo profile."""
        if n == 0:
            return np.empty((0, 3))
        if self.profile == "hernquist":
            m_max = truncated_hernquist_mass_fraction(self.r_max, self.a)
            sqrt_u = np.sqrt(rng.uniform(0.0, m_max, size=n))
            r = self.a * sqrt_u / (1.0 - sqrt_u)
        else:
            u = rng.uniform(0.0, 1.0, size=n)
            r = np.interp(u, self._cdf_tab, self._r_tab)

        cos_theta = rng.uniform(-1.0, 1.0, size=n)
        sin_theta = np.sqrt(np.maximum(1.0 - cos_theta**2, 0.0))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
        return np.column_stack((r * sin_theta * np.cos(phi), r * sin_theta * np.sin(phi), r * cos_theta))


def sech2_disk_density(
    R: np.ndarray, z: np.ndarray, M: float, r_scale: float, z_0: float, r_cut: float
) -> np.ndarray:
    """Truncated exponential-sech^2 3D disk density normalized to total mass M."""
    if M <= 0.0:
        return np.zeros_like(R)
    x_cut = r_cut / r_scale
    mass_frac_in_cut = 1.0 - (1.0 + x_cut) * np.exp(-x_cut)
    sech = 1.0 / np.cosh(np.clip(z / z_0, -50.0, 50.0))
    rho = (M / (4.0 * np.pi * z_0 * r_scale**2 * mass_frac_in_cut)) * np.exp(-R / r_scale) * (sech**2)
    return np.where(R <= r_cut, rho, 0.0)


# -----------------------------------------------------------------------------
# Axisymmetric Potential Solver and Derivatives
# -----------------------------------------------------------------------------

def build_log_grid(r_min: float, r_max: float, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a logarithmic 1D grid starting at 0, returning (edges, centers, widths)."""
    edges = np.concatenate(([0.0], np.geomspace(r_min, r_max, n)))
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    return edges, centers, widths


def axisymmetric_ring_potential(
    R_grid: np.ndarray,
    z_grid: np.ndarray,
    dR: np.ndarray,
    dz: np.ndarray,
    rho_rz: np.ndarray,
    rel_mass_cut: float = 1e-10,
) -> np.ndarray:
    """
    Compute exact gravitational potential Phi(R, z) of an axisymmetric,
    z-symmetric density rho(R, z >= 0) via circular ring potentials.
    Source rings with mass <= rel_mass_cut * max(dM) are pruned (<1e-9 error).
    """
    RR, ZZ = np.meshgrid(R_grid, z_grid, indexing="ij")
    dM = 2.0 * np.pi * RR * rho_rz * dR[:, None] * dz[None, :]
    max_m = float(np.max(dM))
    if max_m <= 0.0:
        return np.zeros_like(RR)

    R_src = RR.ravel()
    z_src = ZZ.ravel()
    M_src = dM.ravel()
    eps2 = (0.5 * np.minimum(dR[:, None], dz[None, :])).ravel() ** 2

    mask = M_src > (rel_mass_cut * max_m)
    R_src, z_src, M_src, eps2 = R_src[mask], z_src[mask], M_src[mask], eps2[mask]

    R_tgt = RR.ravel()
    z_tgt = ZZ.ravel()
    phi_flat = np.zeros_like(R_tgt)
    chunk = 256

    for i0 in range(0, R_tgt.size, chunk):
        i1 = min(i0 + chunk, R_tgt.size)
        Rt = R_tgt[i0:i1, None]
        zt = z_tgt[i0:i1, None]

        R_sum2 = (Rt + R_src[None, :]) ** 2
        four_RR = 4.0 * Rt * R_src[None, :]

        pot_chunk = np.zeros((i1 - i0, R_src.size))
        for sign in (+1.0, -1.0):
            dz2 = (zt - sign * z_src[None, :]) ** 2
            denom2 = R_sum2 + dz2 + eps2[None, :]
            m = np.clip(four_RR / denom2, 0.0, 1.0 - 1e-12)
            pot_chunk += ellipk(m) / np.sqrt(denom2)

        phi_flat[i0:i1] = -(2.0 * G_GADGET / np.pi) * (pot_chunk @ M_src)

    return phi_flat.reshape(RR.shape)


def build_ring_greens_matrix(
    R_act: np.ndarray,
    z_act: np.ndarray,
    eps2_act: np.ndarray,
) -> np.ndarray:
    """
    Precompute the symmetric circular-ring Green's function matrix G_{ij} (float32)
    on active (R, z >= 0) gas cells so hydrostatic iterations reduce to millisecond
    matrix-vector products: phi_act = G_mat @ dM_act.
    """
    n = R_act.size
    G_mat = np.empty((n, n), dtype=np.float32)
    prefactor = -(2.0 * G_GADGET / np.pi)
    chunk = 256

    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        Rt = R_act[i0:i1, None]
        zt = z_act[i0:i1, None]

        R_sum2 = (Rt + R_act[None, :]) ** 2
        four_RR = 4.0 * Rt * R_act[None, :]

        pot_chunk = np.zeros((i1 - i0, n), dtype=np.float64)
        for sign in (+1.0, -1.0):
            dz2 = (zt - sign * z_act[None, :]) ** 2
            denom2 = R_sum2 + dz2 + eps2_act[None, :]
            m = np.clip(four_RR / denom2, 0.0, 1.0 - 1e-12)
            pot_chunk += ellipk(m) / np.sqrt(denom2)

        G_mat[i0:i1] = (prefactor * pot_chunk).astype(np.float32)

    return G_mat


def spherical_average_potential(
    r_1d: np.ndarray,
    R_grid: np.ndarray,
    z_grid: np.ndarray,
    phi_disk_rz: np.ndarray,
    phi_sph_fn,
    M_tot_disk: float,
    n_quad: int = 16,
) -> np.ndarray:
    """
    Compute the spherically averaged total potential Phi_bar(r) = Phi_sph(r) + <Phi_disk>(r)
    using Gauss-Legendre quadrature over cos(theta) in [0, 1].
    """
    spl_disk = RectBivariateSpline(R_grid, z_grid, phi_disk_rz, kx=3, ky=3, s=0.0)
    mu_nodes, mu_weights = leggauss(n_quad)
    cos_t = 0.5 * (mu_nodes + 1.0)
    w_t = 0.5 * mu_weights
    sin_t = np.sqrt(np.maximum(1.0 - cos_t**2, 0.0))

    r_max_grid = min(R_grid[-1], z_grid[-1])
    phi_disk_bar = np.empty_like(r_1d)
    inside = r_1d <= r_max_grid
    if np.any(inside):
        ri = r_1d[inside]
        R_eval = np.clip(ri[:, None] * sin_t[None, :], R_grid[0], R_grid[-1])
        z_eval = np.clip(ri[:, None] * cos_t[None, :], z_grid[0], z_grid[-1])
        vals = spl_disk.ev(R_eval.ravel(), z_eval.ravel()).reshape(ri.size, n_quad)
        phi_disk_bar[inside] = vals @ w_t
    if np.any(~inside):
        phi_disk_bar[~inside] = -G_GADGET * M_tot_disk / r_1d[~inside]

    phi_bar = phi_sph_fn(r_1d) + phi_disk_bar
    return np.maximum.accumulate(phi_bar)


def compute_potential_derivatives(
    R_grid: np.ndarray, z_grid: np.ndarray, phi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth dPhi/dR, dPhi/dz, and d2Phi/dR2 via bicubic spline interpolation."""
    spl = RectBivariateSpline(R_grid, z_grid, phi, kx=3, ky=3, s=0.0)
    dphi_dR = spl(R_grid, z_grid, dx=1, dy=0)
    dphi_dz = spl(R_grid, z_grid, dx=0, dy=1)
    d2phi_dR2 = spl(R_grid, z_grid, dx=2, dy=0)
    return dphi_dR, dphi_dz, d2phi_dR2


# -----------------------------------------------------------------------------
# Eddington Inversion f(E), Peebles Spin, and Jeans / Hydrostatic Solvers
# -----------------------------------------------------------------------------

def compute_peebles_lambda(
    pos: np.ndarray,
    vel: np.ndarray,
    m_part: float,
    phi_part: np.ndarray,
) -> tuple[float, float]:
    """
    Compute the signed Peebles (1969) spin parameter for a particle component:
        lambda_P = J_z * |E|^{1/2} / (G * M^{5/2})
    where E = T + W, T = 0.5 * sum(m * v^2), and W = 0.5 * sum(m * phi_tot).

    Returns (lambda_P, lambda_P_max), where lambda_P_max corresponds to 100% prograde alignment.
    """
    n = len(pos)
    if n == 0 or m_part <= 0.0:
        return 0.0, 0.0
    M = m_part * n
    Lz = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
    Jz = m_part * float(np.sum(Lz))
    Jmax = m_part * float(np.sum(np.abs(Lz)))

    T = 0.5 * m_part * float(np.sum(vel[:, 0] ** 2 + vel[:, 1] ** 2 + vel[:, 2] ** 2))
    W = 0.5 * m_part * float(np.sum(phi_part))
    E_abs = abs(T + W)
    denom = G_GADGET * (M ** 2.5)
    if denom <= 0.0 or E_abs <= 0.0:
        return 0.0, 0.0
    factor = np.sqrt(E_abs) / denom
    return Jz * factor, Jmax * factor


def _apply_lynden_bell_spin(
    rng: np.random.Generator,
    pos: np.ndarray,
    vel: np.ndarray,
    m_part: float,
    phi_part: np.ndarray,
    spin_frac: float = 0.0,
    target_peebles_lambda: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Apply Lynden-Bell tangential velocity reversal (v_phi -> -v_phi) to match
    either a specified spin_frac in [-1, 1] or a target Peebles (1969) lambda_P.
    Preserves v^2, |E|, and the exact isotropic f(E) equilibrium.

    Returns (velocities_xyz, lambda_P_actual, effective_spin_frac).
    """
    vel = vel.copy()
    if len(pos) == 0:
        return vel, 0.0, 0.0

    lam_cur, lam_max = compute_peebles_lambda(pos, vel, m_part, phi_part)

    if target_peebles_lambda is not None:
        if abs(target_peebles_lambda) > lam_max:
            raise ValueError(
                f"Requested |halo_lambda|={abs(target_peebles_lambda):.4f} exceeds the "
                f"maximum attainable Peebles spin lambda_max={lam_max:.4f} for this halo."
            )
        if target_peebles_lambda == 0.0:
            return vel, lam_cur, 0.0

        Lz = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
        delta_lam = target_peebles_lambda - lam_cur
        target_sign = 1.0 if delta_lam > 0.0 else -1.0
        wrong_sense = (Lz * target_sign) < 0.0

        lam_wrong = lam_max * (
            float(np.sum(np.abs(Lz[wrong_sense]))) / max(float(np.sum(np.abs(Lz))), 1e-30)
        )
        p_flip = float(np.clip(abs(delta_lam) / max(2.0 * lam_wrong, 1e-30), 0.0, 1.0))
        eff_spin = target_peebles_lambda / max(lam_max, 1e-30)
    else:
        if spin_frac == 0.0:
            return vel, lam_cur, 0.0
        Lz = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
        target_sign = 1.0 if spin_frac > 0.0 else -1.0
        wrong_sense = (Lz * target_sign) < 0.0
        p_flip = abs(spin_frac)
        eff_spin = spin_frac

    flip = wrong_sense & (rng.uniform(0.0, 1.0, size=len(pos)) < p_flip)
    if np.any(flip):
        R = np.maximum(np.hypot(pos[flip, 0], pos[flip, 1]), 1e-12)
        ex = pos[flip, 0] / R
        ey = pos[flip, 1] / R
        v_phi = -vel[flip, 0] * ey + vel[flip, 1] * ex
        vel[flip, 0] += 2.0 * v_phi * ey
        vel[flip, 1] -= 2.0 * v_phi * ex

    lam_actual, _ = compute_peebles_lambda(pos, vel, m_part, phi_part)
    return vel, lam_actual, eff_spin


def sample_eddington_velocities(
    rng: np.random.Generator,
    pos: np.ndarray,
    rho_fn,
    r_1d: np.ndarray,
    phi_bar: np.ndarray,
    m_part: float = 0.0,
    spin_frac: float = 0.0,
    target_peebles_lambda: float | None = None,
    n_r_cdf: int = 256,
    n_v_cdf: int = 256,
) -> tuple[np.ndarray, float, float, float]:
    """
    Sample isotropic velocities from the exact Eddington inversion distribution
    function f(E) in the spherically averaged total potential Psi(r) = -Phi_bar(r):

        f(E) = (1 / (sqrt(2) * pi^2)) * int_0^{sqrt(E - Psi_min)} (d^2 rho / dPsi^2)(E - t^2) dt

    Returns (velocities_xyz, median_density_recovery_rel_err, lambda_P_actual, eff_spin_frac).
    """
    if len(pos) == 0:
        return np.empty((0, 3)), 0.0, 0.0, 0.0

    psi_1d = np.minimum.accumulate(-phi_bar)
    keep = np.concatenate(([True], np.diff(psi_1d) < -1e-12 * np.maximum(psi_1d[:-1], 1.0)))
    r_u = r_1d[keep]
    psi_u = psi_1d[keep]
    rho_u = rho_fn(r_u)

    dpsi_dr = np.minimum(np.gradient(psi_u, r_u, edge_order=2), -1e-30)
    drho_dr = np.gradient(rho_u, r_u, edge_order=2)
    drho_dpsi = drho_dr / dpsi_dr
    d2rho_dpsi2 = np.gradient(drho_dpsi, r_u, edge_order=2) / dpsi_dr

    psi_asc = psi_u[::-1]
    d2_asc = d2rho_dpsi2[::-1]
    psi_min, psi_max = float(psi_asc[0]), float(psi_asc[-1])

    # Chebyshev-clustered energy grid for accuracy near both the inner cusp and outer cutoff
    n_e = 512
    s = np.linspace(0.0, 1.0, n_e)
    E_grid = psi_min + (psi_max - psi_min) * (0.5 * (1.0 - np.cos(np.pi * s)))
    E_grid = np.maximum(E_grid, psi_min + 1e-12)

    xi, wi = leggauss(64)
    u_t = 0.5 * (xi + 1.0)
    w_t = 0.5 * wi

    t_max = np.sqrt(np.maximum(E_grid - psi_min, 0.0))
    t_eval = t_max[:, None] * u_t[None, :]
    psi_eval = E_grid[:, None] - t_eval**2
    d2_eval = np.interp(psi_eval, psi_asc, d2_asc, left=0.0, right=0.0)
    f_E = (1.0 / (np.sqrt(2.0) * np.pi**2)) * (t_max * (d2_eval @ w_t))
    f_E = np.maximum(f_E, 0.0)

    r_part = np.linalg.norm(pos, axis=1)
    r_lo = max(r_u[0], min(float(np.min(r_part)) * 0.9, r_u[1]))
    r_hi = min(r_u[-1], max(float(np.max(r_part)) * 1.01, r_u[-2]))
    r_cdf = np.geomspace(r_lo, r_hi, n_r_cdf)
    psi_cdf = np.interp(r_cdf, r_u, psi_u)
    v_esc_cdf = np.sqrt(np.maximum(2.0 * (psi_cdf - psi_min), 1e-12))

    w_edges = np.linspace(0.0, 1.0, n_v_cdf + 1)
    w_mid = 0.5 * (w_edges[:-1] + w_edges[1:])
    dw = np.diff(w_edges)

    E_eval = psi_cdf[:, None] - 0.5 * (v_esc_cdf[:, None] * w_mid[None, :]) ** 2
    f_eval = np.interp(E_eval, E_grid, f_E, left=0.0, right=0.0)
    pdf_w = (w_mid[None, :] ** 2) * f_eval

    rho_rec = 4.0 * np.pi * (v_esc_cdf**3) * np.sum(pdf_w * dw[None, :], axis=1)
    rho_true = rho_fn(r_cdf)
    mid_mask = (r_cdf > 5.0 * r_u[0]) & (r_cdf < 0.7 * r_u[-1]) & (rho_true > 0)
    rel_err = (
        float(np.median(np.abs(rho_rec[mid_mask] - rho_true[mid_mask]) / rho_true[mid_mask]))
        if np.any(mid_mask)
        else 0.0
    )

    cdf_vals = np.cumsum(pdf_w * dw[None, :], axis=1)
    row_sum = cdf_vals[:, -1:]
    bad_rows = row_sum[:, 0] <= 1e-30
    if np.any(bad_rows):
        cdf_vals[bad_rows] = np.linspace(1.0 / n_v_cdf, 1.0, n_v_cdf)
        row_sum[bad_rows] = 1.0
    cdf_vals /= row_sum
    cdf_w = np.hstack((np.zeros((n_r_cdf, 1)), cdf_vals))

    idx = np.clip(np.searchsorted(r_cdf, r_part), 0, n_r_cdf - 1)
    u_v = rng.uniform(0.0, 1.0, size=len(pos))
    w_sample = np.empty(len(pos))
    for j in np.unique(idx):
        mask = idx == j
        w_sample[mask] = np.interp(u_v[mask], cdf_w[j], w_edges)

    psi_p = np.interp(r_part, r_u, psi_u)
    v_esc_p = np.sqrt(np.maximum(2.0 * (psi_p - psi_min), 0.0))
    v_mag = w_sample * v_esc_p

    cos_t = rng.uniform(-1.0, 1.0, size=len(pos))
    sin_t = np.sqrt(np.maximum(1.0 - cos_t**2, 0.0))
    phi_v = rng.uniform(0.0, 2.0 * np.pi, size=len(pos))
    vel = np.column_stack((
        v_mag * sin_t * np.cos(phi_v),
        v_mag * sin_t * np.sin(phi_v),
        v_mag * cos_t,
    ))

    phi_p = -psi_p
    vel, lam_actual, eff_spin = _apply_lynden_bell_spin(
        rng, pos, vel, m_part, phi_p,
        spin_frac=spin_frac,
        target_peebles_lambda=target_peebles_lambda,
    )
    return vel, rel_err, lam_actual, eff_spin


def solve_vertical_hydrostatic_gas(
    R_grid: np.ndarray,
    dz: np.ndarray,
    phi_tot: np.ndarray,
    M_gas: float,
    r_gas: float,
    r_cut_gas: float,
    cs2: float,
) -> np.ndarray:
    """Solve vertical hydrostatic rho_gas(R, z) at fixed Sigma_gas(R) and isothermal cs2."""
    if M_gas <= 0.0:
        return np.zeros_like(phi_tot)

    x_cut = r_cut_gas / r_gas
    mass_frac = 1.0 - (1.0 + x_cut) * np.exp(-x_cut)
    sigma_gas = (M_gas / (2.0 * np.pi * r_gas**2 * mass_frac)) * np.exp(-R_grid / r_gas)
    sigma_gas = np.where(R_grid <= r_cut_gas, sigma_gas, 0.0)

    dphi = np.maximum(phi_tot - phi_tot[:, 0:1], 0.0)
    vert = np.exp(-np.clip(dphi / cs2, 0.0, 700.0))
    norm = 2.0 * np.sum(vert * dz[None, :], axis=1)
    norm = np.maximum(norm, 1e-30)
    rho_mid = sigma_gas / norm
    return rho_mid[:, None] * vert


def solve_vertical_hydrostatic_pressure(
    z_grid: np.ndarray,
    dphi_dz: np.ndarray,
    rho_gas: np.ndarray,
    cs2_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate dP/dz = -rho * dPhi/dz from z to infinity for a fixed gas density profile."""
    integrand = rho_gas * dphi_dz
    dz = np.diff(z_grid)
    trap = 0.5 * (integrand[:, :-1] + integrand[:, 1:]) * dz[None, :]
    P_rz = np.zeros_like(rho_gas)
    P_rz[:, :-1] = np.cumsum(trap[:, ::-1], axis=1)[:, ::-1]
    P_rz = np.maximum(P_rz, 0.0)

    cs2_rz = np.where(rho_gas > 1e-30, P_rz / np.maximum(rho_gas, 1e-30), cs2_min)
    cs2_rz = np.maximum(cs2_rz, cs2_min)
    P_rz = rho_gas * cs2_rz
    return P_rz, cs2_rz


def compute_jeans_moments(
    R_grid: np.ndarray,
    z_grid: np.ndarray,
    dphi_dR: np.ndarray,
    dphi_dz: np.ndarray,
    rho: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve cylindrical Jeans equations for sigma_z^2 and <v_phi^2> assuming sigma_R = sigma_z."""
    integrand = rho * dphi_dz
    dz = np.diff(z_grid)
    trap = 0.5 * (integrand[:, :-1] + integrand[:, 1:]) * dz[None, :]
    integral = np.zeros_like(rho)
    integral[:, :-1] = np.cumsum(trap[:, ::-1], axis=1)[:, ::-1]

    rho_safe = np.maximum(rho, 1e-30)
    sigma_z2 = np.maximum(integral / rho_safe, 0.0)

    p_rz = rho * sigma_z2
    dp_dR = np.gradient(p_rz, R_grid, axis=0, edge_order=2)
    vphi2 = sigma_z2 + (R_grid[:, None] / rho_safe) * dp_dR + R_grid[:, None] * dphi_dR
    vphi2 = np.maximum(vphi2, 0.0)
    return sigma_z2, vphi2


# -----------------------------------------------------------------------------
# Particle Position and Velocity Samplers
# -----------------------------------------------------------------------------

def sample_exponential_radii(rng: np.random.Generator, n: int, r_scale: float, r_cut: float) -> np.ndarray:
    """Sample cylindrical radii from p(R) ~ R * exp(-R / r_scale) truncated at r_cut."""
    if n == 0:
        return np.empty(0)
    x_grid = np.linspace(0.0, r_cut / r_scale, 8192)
    cdf = 1.0 - (1.0 + x_grid) * np.exp(-x_grid)
    cdf /= cdf[-1]
    return np.interp(rng.uniform(0.0, 1.0, size=n), cdf, x_grid) * r_scale


def sample_sech2_disk_positions(
    rng: np.random.Generator, n: int, r_scale: float, z_0: float, r_cut: float
) -> np.ndarray:
    """Sample 3D Cartesian positions for a truncated exponential-sech^2 disk."""
    if n == 0:
        return np.empty((0, 3))
    R = sample_exponential_radii(rng, n, r_scale, r_cut)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    u_z = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
    z = z_0 * np.arctanh(2.0 * u_z - 1.0)
    return np.column_stack((R * np.cos(phi), R * np.sin(phi), z))


def sample_gas_disk_positions_vectorized(
    rng: np.random.Generator,
    n: int,
    r_gas: float,
    r_cut_gas: float,
    R_grid: np.ndarray,
    z_edges: np.ndarray,
    dz: np.ndarray,
    rho_gas: np.ndarray,
) -> np.ndarray:
    """Sample 3D Cartesian positions for a vertically hydrostatic gas disk (vectorized by R bin)."""
    if n == 0:
        return np.empty((0, 3))
    R = sample_exponential_radii(rng, n, r_gas, r_cut_gas)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)

    cdf_vals = np.cumsum(rho_gas * dz[None, :], axis=1)
    cdf_vals /= np.maximum(cdf_vals[:, -1:], 1e-30)
    cdf_z = np.hstack((np.zeros((len(R_grid), 1)), cdf_vals))

    idx = np.clip(np.searchsorted(R_grid, R), 0, len(R_grid) - 1)
    u_z = rng.uniform(0.0, 1.0, size=n)
    z_abs = np.empty(n)
    for j in np.unique(idx):
        mask = idx == j
        z_abs[mask] = np.interp(u_z[mask], cdf_z[j], z_edges)

    sign = rng.choice(np.array([-1.0, 1.0]), size=n)
    return np.column_stack((R * np.cos(phi), R * np.sin(phi), sign * z_abs))


def sample_hernquist_positions(rng: np.random.Generator, n: int, a: float, r_max: float) -> np.ndarray:
    """Sample 3D Cartesian positions from a Hernquist sphere truncated at r_max."""
    if n == 0:
        return np.empty((0, 3))
    m_max = truncated_hernquist_mass_fraction(r_max, a)
    sqrt_u = np.sqrt(rng.uniform(0.0, m_max, size=n))
    r = a * sqrt_u / (1.0 - sqrt_u)
    cos_theta = rng.uniform(-1.0, 1.0, size=n)
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta**2, 0.0))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.column_stack((r * sin_theta * np.cos(phi), r * sin_theta * np.sin(phi), r * cos_theta))


def sample_bound_gaussian_cyl_vel(
    rng: np.random.Generator,
    vphi_mean: np.ndarray,
    sig_R: np.ndarray,
    sig_phi: np.ndarray,
    sig_z: np.ndarray,
    v_esc: np.ndarray,
    v_esc_frac: float = 0.95,
    max_iter: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample cylindrical Gaussian velocities bounded by v_esc_frac * v_esc."""
    v_R = rng.normal(0.0, sig_R)
    v_phi = rng.normal(vphi_mean, sig_phi)
    v_z = rng.normal(0.0, sig_z)
    v_lim2 = (v_esc_frac * v_esc) ** 2

    for _ in range(max_iter):
        unbound = (v_R**2 + v_phi**2 + v_z**2) > v_lim2
        if not np.any(unbound):
            break
        v_R[unbound] = rng.normal(0.0, sig_R[unbound])
        v_phi[unbound] = rng.normal(vphi_mean[unbound], sig_phi[unbound])
        v_z[unbound] = rng.normal(0.0, sig_z[unbound])

    v2 = v_R**2 + v_phi**2 + v_z**2
    still_bad = v2 > v_lim2
    if np.any(still_bad):
        scale = np.sqrt(v_lim2[still_bad] / v2[still_bad])
        v_R[still_bad] *= scale
        v_phi[still_bad] *= scale
        v_z[still_bad] *= scale

    return v_R, v_phi, v_z


def cylindrical_to_cartesian_vel(
    pos: np.ndarray, v_R: np.ndarray, v_phi: np.ndarray, v_z: np.ndarray
) -> np.ndarray:
    """Transform cylindrical velocities (v_R, v_phi, v_z) to Cartesian (vx, vy, vz)."""
    R = np.hypot(pos[:, 0], pos[:, 1])
    R_safe = np.maximum(R, 1e-12)
    cos_p = pos[:, 0] / R_safe
    sin_p = pos[:, 1] / R_safe
    vx = v_R * cos_p - v_phi * sin_p
    vy = v_R * sin_p + v_phi * cos_p
    return np.column_stack((vx, vy, v_z))


# -----------------------------------------------------------------------------
# Gadget-HDF5 (Format 3) Output
# -----------------------------------------------------------------------------

def write_gadget_hdf5(
    filename: str,
    particles: dict[int, dict[str, np.ndarray]],
    double_precision: bool = False,
    long_ids: bool = False,
    has_metals: bool = False,
) -> None:
    """Atomically write particle datasets to a Gadget-HDF5 (ICFormat = 3) file."""
    float_dtype = np.float64 if double_precision else np.float32
    num_part = np.zeros(6, dtype=np.int64)
    for ptype, data in particles.items():
        num_part[ptype] = len(data["Masses"])
    total_n = int(num_part.sum())
    id_dtype = np.uint64 if (long_ids or total_n >= 2**31) else np.uint32

    num_low = (num_part & 0xFFFFFFFF).astype(np.uint32)
    num_high = (num_part >> 32).astype(np.uint32)

    target = Path(filename)
    with TemporaryDirectory(prefix=".makedisk-", dir=target.parent) as temporary_dir:
        temporary_file = Path(temporary_dir) / "particles.hdf5"
        with h5py.File(temporary_file, "w") as f:
            hdr = f.create_group("Header")
            hdr.attrs["NumPart_ThisFile"] = num_part.astype(np.int32)
            hdr.attrs["NumPart_Total"] = num_low
            hdr.attrs["NumPart_Total_HighWord"] = num_high
            hdr.attrs["MassTable"] = np.zeros(6, dtype=np.float64)
            hdr.attrs["Time"] = np.float64(0.0)
            hdr.attrs["Redshift"] = np.float64(0.0)
            hdr.attrs["BoxSize"] = np.float64(0.0)
            hdr.attrs["NumFilesPerSnapshot"] = np.int32(1)
            hdr.attrs["Omega0"] = np.float64(0.0)
            hdr.attrs["OmegaLambda"] = np.float64(0.0)
            hdr.attrs["HubbleParam"] = np.float64(1.0)
            hdr.attrs["Flag_Sfr"] = np.int32(0)
            hdr.attrs["Flag_Cooling"] = np.int32(0)
            hdr.attrs["Flag_Feedback"] = np.int32(0)
            hdr.attrs["Flag_StellarAge"] = np.int32(0)
            hdr.attrs["Flag_Metals"] = np.int32(1 if has_metals else 0)
            hdr.attrs["Flag_DoublePrecision"] = np.int32(1 if double_precision else 0)
            hdr.attrs["Flag_IC_Info"] = np.int32(0)

            pid_offset = 1
            for ptype in sorted(particles.keys()):
                data = particles[ptype]
                n = len(data["Masses"])
                if n == 0:
                    continue
                grp = f.create_group(f"PartType{ptype}")
                grp.create_dataset("Coordinates", data=data["Coordinates"].astype(float_dtype, copy=False))
                grp.create_dataset("Velocities", data=data["Velocities"].astype(float_dtype, copy=False))
                grp.create_dataset("Masses", data=data["Masses"].astype(float_dtype, copy=False))
                grp.create_dataset("ParticleIDs", data=np.arange(pid_offset, pid_offset + n, dtype=id_dtype))
                pid_offset += n

                for opt_key in ("InternalEnergy", "SmoothingLength", "Metallicity"):
                    if opt_key in data:
                        grp.create_dataset(opt_key, data=data[opt_key].astype(float_dtype, copy=False))
        os.replace(temporary_file, target)


# -----------------------------------------------------------------------------
# Main Galaxy Generator Pipeline
# -----------------------------------------------------------------------------

def generate_isolated_galaxy(params: GalaxyParams) -> dict:
    """
    Generate an equilibrium isolated disk galaxy IC and write it to Gadget-HDF5.

    Returns a summary dictionary containing virial quantities, stability metrics,
    realized halo spin, and the midplane circular velocity curve.
    """
    t0 = time.perf_counter()
    float_dtype = np.float64 if params.double_precision else np.float32

    # Validate parameter types and physical bounds
    for field in fields(params):
        if field.name == "v200" and params.M200 is not None:
            continue
        value = getattr(params, field.name)
        if field.type == float | None and value is None:
            continue
        if field.type in (float, float | None):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{field.name} must be a finite number, got {value!r}.")
        elif field.type is int:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{field.name} must be an integer, got {value!r}.")

    if params.halo_lambda is not None and params.halo_spin_frac != 0.0:
        raise ValueError("Specify at most one of halo_lambda or nonzero halo_spin_frac.")
    if not (-1.0 <= params.halo_spin_frac <= 1.0):
        raise ValueError(f"halo_spin_frac must be in [-1, 1], got {params.halo_spin_frac!r}.")

    mode = params.gas_vertical_mode.lower()
    if mode not in ("solve_z", "solve_temp", "fixed"):
        raise ValueError(
            f"Unsupported gas_vertical_mode={params.gas_vertical_mode!r}; "
            "expected 'solve_z', 'solve_temp', or 'fixed'."
        )
    halo_method = params.halo_vel_method.lower()
    if halo_method not in ("eddington", "jeans"):
        raise ValueError(
            f"Unsupported halo_vel_method={params.halo_vel_method!r}; "
            "expected 'eddington' or 'jeans'."
        )

    # 1. Virial scaling and component masses at redshift z
    Hz = hubble_at_z(params.h, params.redshift, params.omega_m, params.omega_l)
    if params.M200 is not None:
        M200 = params.M200
        r200 = (G_GADGET * M200 / (100.0 * Hz**2)) ** (1.0 / 3.0)
        v200 = 10.0 * Hz * r200
    else:
        v200 = params.v200
        r200 = v200 / (10.0 * Hz)
        M200 = v200**3 / (10.0 * G_GADGET * Hz)

    M_d = params.m_d * M200
    M_gas = params.f_gas * M_d
    M_star = (1.0 - params.f_gas) * M_d
    M_b = params.m_b * M200
    M_bh = params.m_bh * M200
    M_dm = M200 - M_d - M_b - M_bh

    for count_name, mass in (
        ("n_gas", M_gas),
        ("n_halo", M_dm),
        ("n_disk", M_star),
        ("n_bulge", M_b),
    ):
        count = getattr(params, count_name)
        if count < 0:
            raise ValueError(f"{count_name} must be nonnegative, got {count}.")
        if mass > 0.0 and count == 0:
            raise ValueError(f"{count_name} must be positive when its component has positive mass.")

    rng = np.random.default_rng(params.seed)
    r_star = params.r_d
    r_gas = params.r_d if params.r_gas is None else params.r_gas
    r_cut_star = 10.0 * r_star if params.r_cut_star is None else params.r_cut_star
    r_cut_gas = 10.0 * r_gas if params.r_cut_gas is None else params.r_cut_gas
    z_0_gas = (0.1 * r_gas) if params.z_0_gas is None else params.z_0_gas

    # Large bulge outer cutoff (f_cut = (200/201)^2 = 0.9901) for exact self-consistency
    r_max_bulge = 200.0 * params.b_scale
    halo = SphericalHalo(params.halo_profile, M_dm, r200, params.c)

    cs2_const = float(temp_to_cs2(params.gas_temp, params.mu))
    cs2_min = float(temp_to_cs2(params.gas_temp_min, params.mu))

    # 2. Construct cylindrical (R, z >= 0) grid for disk potentials and Jeans solver
    r_max_grid = max(2.0 * r200, r_cut_star, r_cut_gas) * 1.05
    if halo_method == "jeans":
        r_max_grid = max(r_max_grid, halo.r_max * 1.05)
    r_min_grid = 0.01 * min(r_star, r_gas)
    z_min_grid = 0.01 * min(params.z_0, z_0_gas)

    _, R_grid, dR = build_log_grid(r_min_grid, r_max_grid, params.n_R_grid)
    z_edges, z_grid, dz = build_log_grid(z_min_grid, r_max_grid, params.n_z_grid)
    RR, ZZ = np.meshgrid(R_grid, z_grid, indexing="ij")
    r_sph = np.hypot(RR, ZZ)

    def phi_sph_fn(r: np.ndarray) -> np.ndarray:
        out = halo.potential(r)
        if M_b > 0.0:
            out = out + truncated_hernquist_potential(r, M_b, params.b_scale, r_max_bulge)
        if M_bh > 0.0:
            out = out - G_GADGET * M_bh / np.maximum(r, 1e-4)
        return out

    phi_sph = phi_sph_fn(r_sph)

    # Stellar disk potential
    rho_star = sech2_disk_density(RR, ZZ, M_star, r_star, params.z_0, r_cut_star)
    phi_star = axisymmetric_ring_potential(R_grid, z_grid, dR, dz, rho_star)

    # 3. Gas disk density and self-consistent gravitational potential
    rho_gas = np.zeros_like(RR)
    phi_gas = np.zeros_like(RR)
    phi_base = phi_sph + phi_star
    phi_tot = phi_base
    hydro_resid = 0.0
    if M_gas > 0.0 and params.n_gas > 0:
        if mode == "solve_z":
            # Iteration 0 in the external potential gives the broadest vertical gas extent
            # (adding gas self-gravity strictly compresses the disk vertically).
            # Precomputing the ring Green's matrix once on the active gas cells reduces
            # all subsequent iterations to millisecond matrix-vector products.
            hydro_resid = np.inf
            vol_weight = 2.0 * np.pi * RR * dR[:, None] * dz[None, :]
            eps2_grid = (0.5 * np.minimum(dR[:, None], dz[None, :])) ** 2
            G_mat = None
            act_mask = None

            for it in range(params.n_hydro_iter):
                rho_new = solve_vertical_hydrostatic_gas(
                    R_grid, dz, phi_tot, M_gas, r_gas, r_cut_gas, cs2_const
                )
                denom = np.maximum(np.max(rho_new), 1e-30)
                hydro_resid = float(np.max(np.abs(rho_new - rho_gas)) / denom)
                rho_gas = rho_new

                if it == 0:
                    dM_0 = vol_weight * rho_gas
                    act_mask = dM_0 > (1e-10 * float(np.max(dM_0)))
                    n_act = int(np.count_nonzero(act_mask))
                    # Cache Green's matrix if <= 9500 active cells (~360 MB in float32)
                    if 0 < n_act <= 9500:
                        G_mat = build_ring_greens_matrix(
                            RR[act_mask], ZZ[act_mask], eps2_grid[act_mask]
                        )

                if G_mat is not None:
                    dM_act = (vol_weight[act_mask] * rho_gas[act_mask]).astype(np.float32)
                    phi_gas_sub = np.zeros_like(RR)
                    phi_gas_sub[act_mask] = (G_mat @ dM_act).astype(np.float64)
                    phi_tot = phi_base + phi_gas_sub
                else:
                    phi_gas = axisymmetric_ring_potential(R_grid, z_grid, dR, dz, rho_gas)
                    phi_tot = phi_base + phi_gas

                if hydro_resid < params.hydro_tol:
                    break
            else:
                warnings.warn(
                    f"Gas hydrostatic equilibrium did not converge after "
                    f"{max(params.n_hydro_iter, 0)} iterations "
                    f"(residual={hydro_resid:.3g}, tolerance={params.hydro_tol:.3g}). "
                    "Continuing with the current solution.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            # Evaluate full-grid gas potential once after convergence
            if G_mat is not None:
                phi_gas = axisymmetric_ring_potential(R_grid, z_grid, dR, dz, rho_gas)
                phi_tot = phi_base + phi_gas
        else:
            rho_gas = sech2_disk_density(RR, ZZ, M_gas, r_gas, z_0_gas, r_cut_gas)
            phi_gas = axisymmetric_ring_potential(R_grid, z_grid, dR, dz, rho_gas)
            phi_tot = phi_base + phi_gas

    phi_disk_tot = phi_star + phi_gas

    # 4. Bicubic-spline potential derivatives, epicyclic frequencies, and 1D spherical potential
    dphi_dR, dphi_dz, d2phi_dR2 = compute_potential_derivatives(R_grid, z_grid, phi_tot)
    v_esc_grid = np.sqrt(np.maximum(-2.0 * phi_tot, 0.0))

    R_safe = np.maximum(R_grid, 1e-5)
    omega2 = np.maximum(dphi_dR / R_safe[:, None], 1e-12)
    kappa2 = np.maximum(3.0 * omega2 + d2phi_dR2, 1e-12)
    kappa_mid = np.sqrt(kappa2[:, 0])

    r_1d_max = max(halo.r_max, r_max_bulge, r_max_grid) * 1.05
    r_1d = np.geomspace(1e-4 * min(r_star, halo.a, params.b_scale), r_1d_max, 2048)
    phi_bar_1d = spherical_average_potential(
        r_1d, R_grid, z_grid, phi_disk_tot, phi_sph_fn, M_star + M_gas
    )

    # 5. Solve kinematics for disk, gas, and optional Jeans halo
    if halo_method == "jeans":
        rho_dm = halo.density(r_sph)
        sig_z2_dm, vphi2_dm = compute_jeans_moments(R_grid, z_grid, dphi_dR, dphi_dz, rho_dm)

    Q_star_min = np.nan
    if M_star > 0.0 and params.n_disk > 0:
        sig_z2_d, _ = compute_jeans_moments(R_grid, z_grid, dphi_dR, dphi_dz, rho_star)
        sig_R2_d = params.f_R * sig_z2_d

        x_cut_s = r_cut_star / r_star
        sigma_star_R = (
            (M_star / (2.0 * np.pi * r_star**2 * (1.0 - (1.0 + x_cut_s) * np.exp(-x_cut_s))))
            * np.exp(-R_grid / r_star)
        )
        sigma_star_R = np.where(R_grid <= r_cut_star, sigma_star_R, 0.0)
        if params.Q_lim > 0.0:
            sig_R_min = params.Q_lim * 3.36 * G_GADGET * sigma_star_R / np.maximum(kappa_mid, 1e-12)
            taper = R_grid / np.hypot(R_grid, params.z_0)
            sig_R2_d = np.maximum(sig_R2_d, (taper[:, None] * sig_R_min[:, None]) ** 2)

        in_star = (R_grid > 0.5 * r_star) & (R_grid < 0.9 * r_cut_star) & (sigma_star_R > 0)
        if np.any(in_star):
            Q_star = np.sqrt(sig_R2_d[in_star, 0]) * kappa_mid[in_star] / (3.36 * G_GADGET * sigma_star_R[in_star])
            Q_star_min = float(np.min(Q_star))

        sig_phi2_d = sig_R2_d * np.clip(kappa2 / (4.0 * omega2), 0.25, 1.0)
        p_R_d = rho_star * sig_R2_d
        dp_R_dR = np.gradient(p_R_d, R_grid, axis=0, edge_order=2)
        vc2 = np.maximum(R_grid[:, None] * dphi_dR, 0.0)
        vphi_mean2_d = vc2 + sig_R2_d - sig_phi2_d + (R_grid[:, None] / np.maximum(rho_star, 1e-30)) * dp_R_dR
        vphi_mean_d = np.sqrt(np.clip(vphi_mean2_d, 0.0, vc2))

    Q_gas_min = np.nan
    T_gas_med_K = params.gas_temp
    if M_gas > 0.0 and params.n_gas > 0:
        if mode == "solve_temp":
            P_gas_grid, cs2_gas_grid = solve_vertical_hydrostatic_pressure(
                z_grid, dphi_dz, rho_gas, cs2_min
            )
            u_gas_grid = cs2_gas_grid / (params.gamma - 1.0)
        else:
            cs2_gas_grid = np.full_like(rho_gas, cs2_const)
            P_gas_grid = rho_gas * cs2_const
            u_gas_grid = np.full_like(rho_gas, cs2_const / (params.gamma - 1.0))

        if mode == "fixed":
            vphi_gas2 = R_grid[:, None] * dphi_dR
        else:
            dP_dR = np.gradient(P_gas_grid, R_grid, axis=0, edge_order=2)
            vphi_gas2 = R_grid[:, None] * (dphi_dR + dP_dR / np.maximum(rho_gas, 1e-30))
        vphi_gas_grid = np.sqrt(np.maximum(vphi_gas2, 0.0))

        x_cut_g = r_cut_gas / r_gas
        sigma_gas_R = (
            (M_gas / (2.0 * np.pi * r_gas**2 * (1.0 - (1.0 + x_cut_g) * np.exp(-x_cut_g))))
            * np.exp(-R_grid / r_gas)
        )
        in_gas = (R_grid > 0.2 * r_gas) & (R_grid < 0.9 * r_cut_gas) & (sigma_gas_R > 0)
        if np.any(in_gas):
            Q_gas = np.sqrt(cs2_gas_grid[in_gas, 0]) * kappa_mid[in_gas] / (np.pi * G_GADGET * sigma_gas_R[in_gas])
            Q_gas_min = float(np.min(Q_gas))

    def interp2d(field: np.ndarray, pts: np.ndarray) -> np.ndarray:
        return RegularGridInterpolator(
            (R_grid, z_grid), field, bounds_error=False, fill_value=None
        )(pts)

    particles: dict[int, dict[str, np.ndarray]] = {}
    has_metals = (params.gas_metallicity is not None) or (params.star_metallicity is not None)
    eddington_err = 0.0
    halo_lambda_actual = 0.0
    halo_spin_eff = params.halo_spin_frac

    # 6. Sample particle positions, velocities, and thermodynamic fields
    if params.n_halo > 0 and M_dm > 0.0:
        pos = halo.sample_positions(rng, params.n_halo)
        m_dm_part = M_dm / params.n_halo
        if halo_method == "eddington":
            vel, eddington_err, halo_lambda_actual, halo_spin_eff = sample_eddington_velocities(
                rng,
                pos,
                halo.density,
                r_1d,
                phi_bar_1d,
                m_part=m_dm_part,
                spin_frac=params.halo_spin_frac,
                target_peebles_lambda=params.halo_lambda,
            )
        else:
            pts = np.column_stack((np.hypot(pos[:, 0], pos[:, 1]), np.abs(pos[:, 2])))
            sig_rz = np.sqrt(np.maximum(interp2d(sig_z2_dm, pts), 0.0))
            vphi2 = np.maximum(interp2d(vphi2_dm, pts), 0.0)
            v_esc = interp2d(v_esc_grid, pts)
            phi_p = interp2d(phi_tot, pts)

            if params.halo_lambda is not None:
                v_R, v_phi, v_z = sample_bound_gaussian_cyl_vel(
                    rng, np.zeros(params.n_halo), sig_rz, np.sqrt(vphi2), sig_rz, v_esc, params.v_esc_frac
                )
                vel_iso = cylindrical_to_cartesian_vel(pos, v_R, v_phi, v_z)
                vel, halo_lambda_actual, halo_spin_eff = _apply_lynden_bell_spin(
                    rng, pos, vel_iso, m_dm_part, phi_p,
                    target_peebles_lambda=params.halo_lambda,
                )
            else:
                vphi_m = params.halo_spin_frac * np.sqrt(vphi2)
                sig_phi = np.sqrt(np.maximum(vphi2 - vphi_m**2, 0.0))
                v_R, v_phi, v_z = sample_bound_gaussian_cyl_vel(
                    rng, vphi_m, sig_rz, sig_phi, sig_rz, v_esc, params.v_esc_frac
                )
                vel = cylindrical_to_cartesian_vel(pos, v_R, v_phi, v_z)
                halo_lambda_actual, _ = compute_peebles_lambda(pos, vel, m_dm_part, phi_p)

        particles[1] = {
            "Coordinates": pos.astype(float_dtype),
            "Velocities": vel.astype(float_dtype),
            "Masses": np.full(params.n_halo, m_dm_part, dtype=float_dtype),
        }

    if params.n_disk > 0 and M_star > 0.0:
        pos = sample_sech2_disk_positions(rng, params.n_disk, r_star, params.z_0, r_cut_star)
        pts = np.column_stack((np.hypot(pos[:, 0], pos[:, 1]), np.abs(pos[:, 2])))
        sig_R = np.sqrt(np.maximum(interp2d(sig_R2_d, pts), 0.0))
        sig_z = np.sqrt(np.maximum(interp2d(sig_z2_d, pts), 0.0))
        sig_phi = np.sqrt(np.maximum(interp2d(sig_phi2_d, pts), 0.0))
        vphi_m = np.maximum(interp2d(vphi_mean_d, pts), 0.0)
        v_esc = interp2d(v_esc_grid, pts)

        v_R, v_phi, v_z = sample_bound_gaussian_cyl_vel(
            rng, vphi_m, sig_R, sig_phi, sig_z, v_esc, params.v_esc_frac
        )
        vel = cylindrical_to_cartesian_vel(pos, v_R, v_phi, v_z)
        d_star = {
            "Coordinates": pos.astype(float_dtype),
            "Velocities": vel.astype(float_dtype),
            "Masses": np.full(params.n_disk, M_star / params.n_disk, dtype=float_dtype),
        }
        if params.star_metallicity is not None:
            d_star["Metallicity"] = np.full(params.n_disk, params.star_metallicity, dtype=float_dtype)
        particles[2] = d_star

    if params.n_bulge > 0 and M_b > 0.0:
        pos = sample_hernquist_positions(rng, params.n_bulge, params.b_scale, r_max_bulge)
        vel, _, _, _ = sample_eddington_velocities(
            rng,
            pos,
            lambda r: truncated_hernquist_density(r, M_b, params.b_scale, r_max_bulge),
            r_1d,
            phi_bar_1d,
            m_part=M_b / params.n_bulge,
        )
        d_bulge = {
            "Coordinates": pos.astype(float_dtype),
            "Velocities": vel.astype(float_dtype),
            "Masses": np.full(params.n_bulge, M_b / params.n_bulge, dtype=float_dtype),
        }
        if params.star_metallicity is not None:
            d_bulge["Metallicity"] = np.full(params.n_bulge, params.star_metallicity, dtype=float_dtype)
        particles[3] = d_bulge

    if params.n_gas > 0 and M_gas > 0.0:
        if mode == "solve_z":
            pos = sample_gas_disk_positions_vectorized(
                rng, params.n_gas, r_gas, r_cut_gas, R_grid, z_edges, dz, rho_gas
            )
        else:
            pos = sample_sech2_disk_positions(rng, params.n_gas, r_gas, z_0_gas, r_cut_gas)

        pts = np.column_stack((np.hypot(pos[:, 0], pos[:, 1]), np.abs(pos[:, 2])))
        v_phi = np.maximum(interp2d(vphi_gas_grid, pts), 0.0)
        v_esc = interp2d(v_esc_grid, pts)
        v_phi = np.minimum(v_phi, params.v_esc_frac * v_esc)
        zeros = np.zeros(params.n_gas)
        vel = cylindrical_to_cartesian_vel(pos, zeros, v_phi, zeros)

        if mode == "solve_temp":
            u_min = cs2_min / (params.gamma - 1.0)
            u_part = np.maximum(interp2d(u_gas_grid, pts), u_min)
            T_gas_med_K = float(np.median(cs2_to_temp(u_part * (params.gamma - 1.0), params.mu)))
        else:
            u_part = np.full(params.n_gas, cs2_const / (params.gamma - 1.0))

        m_gas_part = M_gas / params.n_gas
        d_gas = {
            "Coordinates": pos.astype(float_dtype),
            "Velocities": vel.astype(float_dtype),
            "Masses": np.full(params.n_gas, m_gas_part, dtype=float_dtype),
            "InternalEnergy": u_part.astype(float_dtype),
        }
        if params.gas_metallicity is not None:
            d_gas["Metallicity"] = np.full(params.n_gas, params.gas_metallicity, dtype=float_dtype)
        if params.write_smoothing_length:
            rho_p = np.maximum(interp2d(rho_gas, pts), 1e-12)
            hsml = (3.0 * params.n_des_ngb * m_gas_part / (4.0 * np.pi * rho_p)) ** (1.0 / 3.0)
            d_gas["SmoothingLength"] = hsml.astype(float_dtype)
        particles[0] = d_gas

    if M_bh > 0.0:
        particles[5] = {
            "Coordinates": np.zeros((1, 3), dtype=float_dtype),
            "Velocities": np.zeros((1, 3), dtype=float_dtype),
            "Masses": np.array([M_bh], dtype=float_dtype),
        }

    # 7. Recenter each component individually in float64 to prevent halo shot noise
    #    from offsetting the thin disk.
    for ptype, d in particles.items():
        if ptype == 5 or len(d["Masses"]) <= 1:
            continue
        m = d["Masses"].astype(np.float64)
        m_sum = m.sum()
        com_pos = (m[:, None] * d["Coordinates"].astype(np.float64)).sum(axis=0) / m_sum
        com_vel = (m[:, None] * d["Velocities"].astype(np.float64)).sum(axis=0) / m_sum
        d["Coordinates"] = (d["Coordinates"].astype(np.float64) - com_pos).astype(float_dtype)
        d["Velocities"] = (d["Velocities"].astype(np.float64) - com_vel).astype(float_dtype)

    # 8. Write Gadget-HDF5 (ICFormat = 3)
    write_gadget_hdf5(
        params.output_file,
        particles,
        double_precision=params.double_precision,
        long_ids=params.long_ids,
        has_metals=has_metals,
    )

    v_circ_mid = np.sqrt(np.maximum(R_grid * dphi_dR[:, 0], 0.0))
    return {
        "elapsed_s": time.perf_counter() - t0,
        "gas_vertical_mode": mode,
        "halo_vel_method": halo_method,
        "halo_lambda_actual": halo_lambda_actual,
        "halo_spin_frac_eff": halo_spin_eff,
        "eddington_rho_err": eddington_err,
        "r200_kpc": r200,
        "M200_1e10Msun": M200,
        "v200_kms": v200,
        "a_halo_kpc": halo.a,
        "r_star_kpc": r_star,
        "r_gas_kpc": r_gas,
        "T_gas_med_K": T_gas_med_K,
        "hydro_resid": hydro_resid,
        "Q_star_min": Q_star_min,
        "Q_gas_min": Q_gas_min,
        "v_circ_max_kms": float(np.max(v_circ_mid)),
        "R_grid": R_grid,
        "v_circ_midplane": v_circ_mid,
    }


# -----------------------------------------------------------------------------
# Command-Line Interface
# -----------------------------------------------------------------------------

def main() -> None:
    """CLI entry point for generating isolated galaxy ICs from JSON configuration."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="MakeDiskPy: Generate an equilibrium isolated disk galaxy IC in Gadget-HDF5 (Format 3)."
    )
    parser.add_argument(
        "-c", "--config", type=str, default=None,
        help="Path to a JSON config file overriding GalaxyParams fields.",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Override output HDF5 file path.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed.",
    )
    parser.add_argument(
        "--dump-default-config", type=str, metavar="FILE", default=None,
        help="Write a template JSON config with all default parameters and exit.",
    )
    args = parser.parse_args()

    if args.dump_default_config is not None:
        with open(args.dump_default_config, "w", encoding="utf-8") as f:
            json.dump(asdict(GalaxyParams()), f, indent=2)
        print(f"Wrote default config template to {args.dump_default_config}")
        return

    valid_keys = {fld.name for fld in fields(GalaxyParams)}
    overrides = {}
    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        unknown = set(user_cfg.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown parameter(s) in {args.config}: {sorted(unknown)}")
        overrides.update(user_cfg)

    if args.output is not None:
        overrides["output_file"] = args.output
    if args.seed is not None:
        overrides["seed"] = args.seed

    cfg = GalaxyParams(**overrides)
    try:
        info = generate_isolated_galaxy(cfg)
    except ValueError as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(
        f"Wrote {cfg.output_file} in {info['elapsed_s']:.2f} s "
        f"(gas: {info['gas_vertical_mode']}, halo: {info['halo_vel_method']})"
    )
    print(
        f"  M200 = {info['M200_1e10Msun']:.3g}e10 Msun, "
        f"r200 = {info['r200_kpc']:.2f} kpc, "
        f"v200 = {info['v200_kms']:.1f} km/s, "
        f"v_c,max = {info['v_circ_max_kms']:.1f} km/s"
    )
    print(
        f"  Q_star,min = {info['Q_star_min']:.2f}, "
        f"Q_gas,min = {info['Q_gas_min']:.2f}, "
        f"T_gas,med = {info['T_gas_med_K']:.0f} K, "
        f"lambda_P = {info['halo_lambda_actual']:.4f} (s={info['halo_spin_frac_eff']:.3f}), "
        f"eddington_err = {info['eddington_rho_err']:.2e}"
    )


if __name__ == "__main__":
    main()