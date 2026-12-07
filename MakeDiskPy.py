"""
MakeDiskPy: Hybrid Axisymmetric Isolated Disk Galaxy Initial Conditions Generator
Output format: Gadget-HDF5 (ICFormat = 3) using Gadget-2/3 & GIZMO header
attributes (verified with GIZMO; direct GADGET-4 HDF5 read-in is untested).

Methodology
-----------
- Spherical components (dark matter halo and stellar bulge):
    Exact isotropic Eddington inversion f(E) in the spherically averaged total
    potential (cf. Kazantzidis et al. 2004), supporting:
      * "hernquist": NFW-matched Hernquist sphere following Springel, Di Matteo
        & Hernquist (2005), where the total galaxy mass equals M200 and the
        inner density matches an NFW halo of mass M200 and concentration c.
      * "nfw": NFW halo smoothly tapered beyond r200 via a C^infinity
        complementary error-function window (cf. DICE; Perret et al. 2014) for
        artifact-free Eddington inversion, with configurable mass normalization
        via nfw_mass_norm ("r200" anchors M_dm(<r200) = M_dm; "total" anchors
        total halo mass M_tot = M_dm).
    Halo rotation can be specified directly via the Peebles (1969) spin
    parameter lambda_P or via a prograde streaming fraction using Lynden-Bell
    tangential velocity reversal.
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
    (R, z) grid, differentiated via bicubic splines.

Unit System (Standard Gadget Units)
-----------------------------------
- Length   : 1.0 kpc      (UnitLength_in_cm         = 3.085678e21)
- Mass     : 1.0e10 Msun  (UnitMass_in_g            = 1.989e43)
- Velocity : 1.0 km/s     (UnitVelocity_in_cm_per_s = 1.0e5)
"""

from dataclasses import asdict, dataclass, fields
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
import time
import warnings

import h5py
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.special import ellipk, erfc

# Physical constants in standard Gadget units (kpc, 1e10 Msun, km/s)
G_GADGET = 43007.1          # kpc (km/s)^2 / (1e10 Msun)
H0_GADGET = 0.1             # 100 h km/s/Mpc = 0.1 h km/s/kpc
K_B_CGS = 1.380649e-16      # erg / K
M_P_CGS = 1.6726219e-24     # g

# Default particle counts when neither n_<comp> nor m_part_<comp> is specified
DEFAULT_N_PART = {
    "gas": 20000,
    "halo": 50000,
    "disk": 30000,
    "bulge": 10000,
}


@dataclass
class GalaxyParams:
    """Configuration parameters for an isolated axisymmetric disk galaxy IC."""

    # Virial and cosmological parameters (specify EITHER M200 [1e10 Msun] OR v200 [km/s])
    M200: float | None = None         # Nominal virial mass [1e10 Msun]; overrides v200 if set
    v200: float = 160.0               # Virial circular velocity [km/s] (used if M200 is None)
    c: float = 12.0                   # NFW concentration parameter c200
    redshift: float = 0.0             # Formation redshift z (sets H(z) for r200 and v200)
    h: float = 0.7                    # Dimensionless Hubble parameter H0 / (100 km/s/Mpc)
    omega_m: float = 0.3              # Matter density parameter (for H(z))
    omega_l: float = 0.7              # Dark energy density parameter (for H(z))

    # Dark matter halo model and rotation
    halo_profile: str = "hernquist"   # "hernquist" (Springel+05 NFW-matched) or "nfw" (smoothly tapered)
    nfw_mass_norm: str = "r200"       # NFW mass anchor: "r200" (M_dm(<r200)=M_dm) or "total" (M_tot=M_dm)
    halo_vel_method: str = "eddington"  # "eddington" (exact f(E), recommended) or "jeans"
    halo_lambda: float | None = None  # Target Peebles (1969) spin lambda_P (signed; mutually exclusive with halo_spin_frac)
    halo_spin_frac: float = 0.0       # Net prograde fraction in [-1, 1] (used if halo_lambda is None)

    # Component mass fractions (relative to M200)
    m_d: float = 0.041                # Total disk mass fraction (stars + gas)
    f_gas: float = 0.2                # Gas mass fraction of the disk (M_gas / M_d), in [0, 1]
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
    gamma: float = 5.0 / 3.0          # Adiabatic index (must be > 1)
    mu: float = 0.6                   # Mean molecular weight (must be > 0)

    # Optional chemistry and SPH fields (absolute metal mass fraction Z, not Z_sun)
    gas_metallicity: float | None = None
    star_metallicity: float | None = None
    write_smoothing_length: bool = True
    n_des_ngb: float = 32.0           # Target neighbor count for initial SmoothingLength estimate

    # Particle counts OR target particle masses [1e10 Msun] (mutually exclusive per component)
    # If both n_<comp> and m_part_<comp> are None, DEFAULT_N_PART is used for nonzero components.
    n_gas: int | None = None
    n_halo: int | None = None
    n_disk: int | None = None
    n_bulge: int | None = None
    m_part_gas: float | None = None
    m_part_halo: float | None = None
    m_part_disk: float | None = None
    m_part_bulge: float | None = None

    # Potential and Jeans grid resolution
    n_R_grid: int = 96
    n_z_grid: int = 64
    n_hydro_iter: int | None = None   # Max solve_z iterations (None = iterate automatically until hydro_tol)
    hydro_tol: float = 1e-3
    strict_convergence: bool = False  # Raise RuntimeError instead of warning if solve_z does not converge

    # Output options
    output_file: str = "isolated_galaxy_ic.hdf5"
    overwrite: bool = False           # Require explicit True (or --force on CLI) to overwrite existing outputs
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


def truncated_hernquist_density(
    r: np.ndarray, M: float, a: float, r_max: float, clip_outer: bool = True
) -> np.ndarray:
    """
    3D density of a Hernquist sphere truncated at r_max and normalized so that
    the enclosed mass within r <= r_max equals M exactly.
    Set clip_outer=False for smooth Eddington inversion out to r >> r_max.
    """
    if M <= 0.0:
        return np.zeros_like(r, dtype=np.float64)
    M_eff = M / truncated_hernquist_mass_fraction(r_max, a)
    r_safe = np.maximum(r, 1e-6)
    rho = (M_eff / (2.0 * np.pi)) * a / (r_safe * (r_safe + a) ** 3)
    return np.where(r <= r_max, rho, 0.0) if clip_outer else rho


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
      - "hernquist": NFW-matched Hernquist sphere (Springel, Di Matteo &
        Hernquist 2005) with large outer cutoff r_max = max(200*a, 10*r200)
        (>99% enclosed mass) and total mass M_tot = M_dm.
      - "nfw": NFW profile smoothly tapered beyond r200 via a C^infinity
        complementary error-function window 0.5 * erfc((r/r_cut - 1) / (sqrt(2)*sigma_cut))
        with r_cut = 1.6*r200, sigma_cut = 0.20, r_max = 3.6*r200. Normalized so
        that the enclosed mass within r200 equals M_dm exactly; the smooth outer
        tail increases M_tot above M_dm while keeping f(E) >= 0 everywhere.
    """

    def __init__(
        self,
        profile: str,
        M_dm: float,
        r200: float,
        c: float,
        nfw_mass_norm: str = "r200",
    ):
        self.profile = profile.lower()
        self.nfw_mass_norm = nfw_mass_norm.lower()
        self.M_dm = M_dm
        self.r200 = r200
        self.c = c
        self.r_s = r200 / c

        if self.profile == "hernquist":
            self.a = hernquist_scale_length(r200, c)
            self.r_max = max(200.0 * self.a, 10.0 * r200)
            self.M_tot = float(M_dm)
            self.M_enc_r200 = float(
                M_dm
                * truncated_hernquist_mass_fraction(r200, self.a)
                / truncated_hernquist_mass_fraction(self.r_max, self.a)
            )
        elif self.profile == "nfw":
            self.a = self.r_s
            self.r_cut = 1.6 * r200
            self.sigma_cut = 0.20
            self.r_max = 3.6 * r200
            self._init_nfw_tables()
        else:
            raise ValueError(f"Unsupported halo_profile: {profile!r}")

    def _init_nfw_tables(self) -> None:
        """Tabulate C^infinity-tapered NFW density, enclosed mass, and potential."""
        r = np.concatenate(([0.0], np.geomspace(1e-5 * self.r_s, self.r_max, 4096)))
        x = np.maximum(r / self.r_s, 1e-12)
        taper = 0.5 * erfc((r / self.r_cut - 1.0) / (np.sqrt(2.0) * self.sigma_cut))
        rho_raw = (1.0 / (x * (1.0 + x) ** 2)) * taper
        rho_raw[0] = rho_raw[1]

        dM = 4.0 * np.pi * (0.5 * (r[:-1] + r[1:])) ** 2 * 0.5 * (rho_raw[:-1] + rho_raw[1:]) * np.diff(r)
        M_enc = np.concatenate(([0.0], np.cumsum(dM)))

        if self.nfw_mass_norm == "r200":
            # Anchor enclosed DM mass inside r200 to M_dm (M_tot > M_dm due to outer taper)
            M_anchor = float(np.interp(self.r200, r, M_enc))
        elif self.nfw_mass_norm == "total":
            # Anchor total truncated DM mass to M_dm (total box mass equals M200)
            M_anchor = float(M_enc[-1])
        else:
            raise ValueError(
                f"Unsupported nfw_mass_norm={self.nfw_mass_norm!r}; expected 'r200' or 'total'."
            )
        scale = self.M_dm / max(M_anchor, 1e-30)

        self._r_tab = r
        self._rho_tab = rho_raw * scale
        self._M_tab = M_enc * scale
        self.M_tot = float(self._M_tab[-1])
        self.M_enc_r200 = float(np.interp(self.r200, self._r_tab, self._M_tab))
        self._cdf_tab = self._M_tab / max(self.M_tot, 1e-30)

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
            return truncated_hernquist_density(r, self.M_tot, self.a, self.r_max)
        return np.interp(np.maximum(r, 1e-6), self._r_tab, self._rho_tab, right=0.0)

    def eddington_density(self, r: np.ndarray) -> np.ndarray:
        """Return smooth 3D density for Eddington inversion without a hard outer cliff."""
        if self.profile == "hernquist":
            return truncated_hernquist_density(r, self.M_tot, self.a, self.r_max, clip_outer=False)
        return np.interp(np.maximum(r, 1e-6), self._r_tab, self._rho_tab, right=0.0)

    def potential(self, r: np.ndarray) -> np.ndarray:
        """Return dark matter gravitational potential [(km/s)^2] at radius r [kpc]."""
        if self.profile == "hernquist":
            return truncated_hernquist_potential(r, self.M_tot, self.a, self.r_max)
        r_arr = np.asarray(r, dtype=np.float64)
        phi = np.interp(r_arr, self._r_tab, self._phi_tab)
        beyond = r_arr > self._r_tab[-1]
        if np.any(beyond):
            phi[beyond] = -G_GADGET * self.M_tot / r_arr[beyond]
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
    # Cell-diagonal softening prevents 1D ring wire-pinching when dz << dR near the midplane
    eps2 = (0.25 * np.hypot(dR[:, None], dz[None, :])).ravel() ** 2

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
    on a subset of active (R, z >= 0) cells so hydrostatic iterations reduce to
    millisecond matrix-vector products: phi_act = G_mat @ dM_act.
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
) -> tuple[np.ndarray, dict[str, float | int], float, float]:
    """
    Sample isotropic velocities from the exact Eddington inversion distribution
    function f(E) in the spherically averaged total potential Psi(r) = -Phi_bar(r):

        f(E) = (1 / (sqrt(2) * pi^2)) * int_0^{sqrt(E - Psi_min)} (d^2 rho / dPsi^2)(E - t^2) dt

    Returns (velocities_xyz, diagnostics_dict, lambda_P_actual, eff_spin_frac),
    where diagnostics_dict reports particle-weighted density recovery quantiles,
    fraction of negative f(E) energy bins clamped to zero, and any uniform fallback count.
    """
    empty_diag: dict[str, float | int] = {
        "median_rel_err": 0.0,
        "p95_rel_err": 0.0,
        "max_rel_err": 0.0,
        "frac_gt_5pct": 0.0,
        "frac_gt_10pct": 0.0,
        "frac_negative_fE": 0.0,
        "n_fallback_uniform": 0,
    }
    if len(pos) == 0:
        return np.empty((0, 3)), empty_diag, 0.0, 0.0

    psi_1d = np.minimum.accumulate(-phi_bar)
    rho_1d = rho_fn(r_1d)
    pos_rho = rho_1d > 0.0
    if np.count_nonzero(pos_rho) >= 8:
        r_1d = r_1d[pos_rho]
        psi_1d = psi_1d[pos_rho]
        rho_1d = rho_1d[pos_rho]
    keep = np.concatenate(([True], np.diff(psi_1d) < -1e-12 * np.maximum(psi_1d[:-1], 1.0)))
    r_u = r_1d[keep]
    psi_u = psi_1d[keep]
    rho_u = rho_1d[keep]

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
    f_E_raw = (1.0 / (np.sqrt(2.0) * np.pi**2)) * (t_max * (d2_eval @ w_t))
    frac_negative_fE = float(np.mean(f_E_raw < 0.0))
    f_E = np.maximum(f_E_raw, 0.0)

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
    err_bin = np.where(rho_true > 0.0, np.abs(rho_rec - rho_true) / np.maximum(rho_true, 1e-30), 0.0)

    cdf_vals = np.cumsum(pdf_w * dw[None, :], axis=1)
    row_sum = cdf_vals[:, -1:]
    bad_rows = row_sum[:, 0] <= 1e-30
    if np.any(bad_rows):
        cdf_vals[bad_rows] = np.linspace(1.0 / n_v_cdf, 1.0, n_v_cdf)
        row_sum[bad_rows] = 1.0
    cdf_vals /= row_sum
    cdf_w = np.hstack((np.zeros((n_r_cdf, 1)), cdf_vals))

    idx = np.clip(np.searchsorted(r_cdf, r_part), 0, n_r_cdf - 1)
    err_part = err_bin[idx]
    n_fallback = int(np.sum(bad_rows[idx]))
    if n_fallback > 0:
        warnings.warn(
            f"Eddington inversion fell back to uniform speed sampling for "
            f"{n_fallback}/{len(pos)} particles due to vanishing f(E) near the outer boundary.",
            RuntimeWarning,
            stacklevel=2,
        )

    diagnostics: dict[str, float | int] = {
        "median_rel_err": float(np.median(err_part)),
        "p95_rel_err": float(np.percentile(err_part, 95.0)),
        "max_rel_err": float(np.max(err_part)),
        "frac_gt_5pct": float(np.mean(err_part > 0.05)),
        "frac_gt_10pct": float(np.mean(err_part > 0.10)),
        "frac_negative_fE": frac_negative_fE,
        "n_fallback_uniform": n_fallback,
    }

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
    return vel, diagnostics, lam_actual, eff_spin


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


def _gas_hydro_residuals(
    rho_new: np.ndarray, rho_old: np.ndarray, R_grid: np.ndarray, r_cut_gas: float
) -> tuple[float, float]:
    """
    Return (global_resid, local_resid) between consecutive gas density fields.
      - global_resid: max(|rho_new - rho_old|) / max(rho_new)
      - local_resid : max over active radii (R <= r_cut_gas) of
                      max_z(|rho_new(R, z) - rho_old(R, z)|) / max_z(rho_new(R, z))
    """
    global_peak = float(np.max(rho_new))
    if global_peak <= 0.0:
        return 0.0, 0.0
    diff = np.abs(rho_new - rho_old)
    global_resid = float(np.max(diff) / global_peak)

    row_peaks = np.max(rho_new, axis=1)
    active_R = (R_grid <= r_cut_gas) & (row_peaks > 1e-12 * global_peak)
    if np.any(active_R):
        local_resid = float(np.max(np.max(diff[active_R], axis=1) / row_peaks[active_R]))
    else:
        local_resid = global_resid
    return global_resid, local_resid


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
    row_totals = cdf_vals[:, -1]
    valid_rows = row_totals > 0.0
    if not np.any(valid_rows):
        raise RuntimeError(
            "Gas vertical density profile is identically zero on all radial grid cells."
        )

    R_valid = R_grid[valid_rows]
    cdf_valid = cdf_vals[valid_rows] / row_totals[valid_rows, None]
    cdf_valid[:, -1] = 1.0
    cdf_z = np.hstack((np.zeros((len(R_valid), 1)), cdf_valid))

    # Map each sampled radius to the nearest valid radial bin inside r_cut_gas
    idx_hi = np.clip(np.searchsorted(R_valid, R), 0, len(R_valid) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)
    use_lo = np.abs(R - R_valid[idx_lo]) <= np.abs(R_valid[idx_hi] - R)
    idx = np.where(use_lo, idx_lo, idx_hi)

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
    """
    Write particle datasets to a Gadget-HDF5 (ICFormat = 3) file using
    Gadget-2/3 & GIZMO header attributes (verified with GIZMO; direct
    GADGET-4 HDF5 read-in has not yet been tested).
    """
    float_dtype = np.float64 if double_precision else np.float32
    num_part = np.zeros(6, dtype=np.int64)
    for ptype, data in particles.items():
        num_part[ptype] = len(data["Masses"])
    total_n = int(num_part.sum())
    id_dtype = np.uint64 if (long_ids or total_n >= 2**31) else np.uint32

    num_low = (num_part & 0xFFFFFFFF).astype(np.uint32)
    num_high = (num_part >> 32).astype(np.uint32)

    with h5py.File(filename, "w") as f:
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


def _format_galaxy_info_text(
    output_hdf5: str,
    params: GalaxyParams,
    info: dict,
) -> str:
    """Format a comprehensive human-readable summary for the companion *_info.txt file."""
    target = Path(output_hdf5)
    info_path = target.with_name(f"{target.stem}_info.txt")

    ed = info["eddington_diag"]
    be = info["bulge_eddington_diag"]
    comps = info["components"]

    lines = [
        "================================================================================",
        "MakeDiskPy Isolated Disk Galaxy Initial Conditions Summary",
        "================================================================================",
        f"Output HDF5 file       : {target.name}",
        f"Info summary file      : {info_path.name}",
        f"Generation time        : {info['elapsed_s']:.2f} s",
        f"Random seed            : {params.seed}",
        f"Precision / ID width   : {'float64' if params.double_precision else 'float32'} / {'uint64' if params.long_ids else 'uint32 (auto uint64 if N >= 2^31)'}",
        "",
        "[1. Virial & Cosmological Parameters]",
        f"  M200_ref             : {info['M200_1e10Msun']:.6g} x 1e10 Msun ({info['M200_1e10Msun'] * 1e10:.6g} Msun)",
        f"  r200                 : {info['r200_kpc']:.4f} kpc",
        f"  v200                 : {info['v200_kms']:.3f} km/s",
        f"  Concentration c200   : {params.c:.4g}",
        f"  Redshift z           : {params.redshift:.4g}",
        f"  Cosmology (h,Om,OL)  : ({params.h:.4g}, {params.omega_m:.4g}, {params.omega_l:.4g})",
        "",
        "[2. Realized Mass Budget & Particle Resolution]",
        f"  M_tot (all particles): {info['M_tot_1e10Msun']:.6g} x 1e10 Msun ({info['M_tot_1e10Msun'] * 1e10:.6g} Msun)",
        f"  M(<r200) (realized)  : {info['M_enc_r200_1e10Msun']:.6g} x 1e10 Msun ({100.0 * info['M_enc_r200_frac']:.2f}% of M200_ref)",
        f"  Total particles      : {info['n_part_total']:,}",
        "",
        f"  {'Component':<12s} {'Type':<6s} {'N_part':>12s} {'M_tot [1e10 Msun]':>18s} {'m_part [1e10 Msun]':>20s} {'m_part [Msun]':>16s}",
        "  " + "-" * 88,
    ]
    for label, ptype_str, key in (
        ("Gas disk", "Type0", "gas"),
        ("DM halo", "Type1", "halo"),
        ("Star disk", "Type2", "disk"),
        ("Bulge", "Type3", "bulge"),
        ("Black hole", "Type5", "bh"),
    ):
        cinfo = comps[key]
        lines.append(
            f"  {label:<12s} {ptype_str:<6s} {cinfo['n_part']:>12,d} "
            f"{cinfo['mass_1e10Msun']:>18.6g} {cinfo['m_part_1e10Msun']:>20.6g} "
            f"{cinfo['m_part_Msun']:>16.6g}"
        )

    lines.extend([
        "",
        "[3. Structural Parameters]",
        f"  Halo profile         : {info['halo_profile']} (nfw_mass_norm={info['nfw_mass_norm']})",
        f"  Halo scale length a  : {info['a_halo_kpc']:.4f} kpc (r_max = {info['r_max_halo_kpc']:.2f} kpc)",
        f"  Stellar disk         : r_d = {info['r_star_kpc']:.4f} kpc, z_0 = {params.z_0:.4f} kpc, r_cut = {info['r_cut_star_kpc']:.4f} kpc",
        f"  Gas disk             : r_gas = {info['r_gas_kpc']:.4f} kpc, z_0_gas = {info['z_0_gas_kpc']:.4f} kpc, r_cut = {info['r_cut_gas_kpc']:.4f} kpc",
        f"  Bulge                : b_scale = {params.b_scale:.4f} kpc (r_max = {info['r_max_bulge_kpc']:.2f} kpc)",
        "",
        "[4. Kinematics, Spin & Stability]",
        f"  Halo velocity method : {info['halo_vel_method']}",
        f"  Peebles spin lambda_P: {info['halo_lambda_actual']:.5f} (eff_spin_frac = {info['halo_spin_frac_eff']:.4f})",
        f"  Max circular speed   : {info['v_circ_max_kms']:.3f} km/s",
        f"  Stellar disk         : f_R = {params.f_R:.3g}, Q_lim = {params.Q_lim:.3g}, Q_star,min = {info['Q_star_min']:.3f}",
        f"  Gas disk             : Q_gas,min = {info['Q_gas_min']:.3f}",
        f"  Escape speed cap     : {params.v_esc_frac:.3g} * v_esc",
        "",
        "[5. Gas Thermodynamics & Hydrostatic Solver]",
        f"  gas_vertical_mode    : {info['gas_vertical_mode']}",
        f"  gas_temp (input)     : {params.gas_temp:.4g} K (T_gas,med realized = {info['T_gas_med_K']:.2f} K)",
        f"  gamma / mu           : {params.gamma:.5g} / {params.mu:.4g}",
        f"  Potential grid       : {params.n_R_grid} x {params.n_z_grid}",
        f"  Hydro iterations     : {info['hydro_n_iter']} (limit={'auto' if params.n_hydro_iter is None else params.n_hydro_iter}, converged={info['hydro_converged']})",
        f"  Hydro residual       : global = {info['hydro_resid']:.3e}, local = {info['hydro_resid_local']:.3e} (tol = {params.hydro_tol:.3e})",
        "",
        "[6. Eddington Inversion Diagnostics]",
        f"  Halo  : med={ed['median_rel_err']:.3e}, p95={ed['p95_rel_err']:.3e}, max={ed['max_rel_err']:.3e}, "
        f">5%={100.0 * ed['frac_gt_5pct']:.2f}%, >10%={100.0 * ed['frac_gt_10pct']:.2f}%, "
        f"neg_fE={100.0 * ed['frac_negative_fE']:.2f}%, fallback={ed['n_fallback_uniform']}",
        f"  Bulge : med={be['median_rel_err']:.3e}, p95={be['p95_rel_err']:.3e}, max={be['max_rel_err']:.3e}, "
        f">5%={100.0 * be['frac_gt_5pct']:.2f}%, >10%={100.0 * be['frac_gt_10pct']:.2f}%, "
        f"neg_fE={100.0 * be['frac_negative_fE']:.2f}%, fallback={be['n_fallback_uniform']}",
        "",
        "[7. Optional Chemistry & SPH Fields]",
        f"  gas_metallicity (Z)  : {params.gas_metallicity}",
        f"  star_metallicity (Z) : {params.star_metallicity}",
        f"  write_smoothing_len  : {params.write_smoothing_length} (n_des_ngb = {params.n_des_ngb:.3g})",
        "================================================================================",
    ])

    return "\n".join(lines) + "\n"


def write_galaxy_info_file(
    output_hdf5: str,
    params: GalaxyParams,
    info: dict,
) -> Path:
    """Write a comprehensive summary file alongside the HDF5 IC (*_info.txt)."""
    target = Path(output_hdf5)
    info_path = target.with_name(f"{target.stem}_info.txt")
    info_path.write_text(_format_galaxy_info_text(output_hdf5, params, info), encoding="utf-8")
    return info_path


# -----------------------------------------------------------------------------
# Parameter Validation and Main Galaxy Generator Pipeline
# -----------------------------------------------------------------------------

def _validate_params(params: GalaxyParams) -> tuple[str, str, str]:
    """Validate parameter types, finiteness, and physical bounds."""
    for field in fields(params):
        if field.name == "v200" and params.M200 is not None:
            continue
        value = getattr(params, field.name)
        if field.type in (float | None, int | None) and value is None:
            continue
        if field.type in (float, float | None):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{field.name} must be a finite number, got {value!r}.")
        elif field.type in (int, int | None):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{field.name} must be an integer, got {value!r}.")
        elif field.type is bool:
            if not isinstance(value, bool):
                raise ValueError(f"{field.name} must be a boolean, got {value!r}.")

    # Virial and cosmological bounds
    if params.M200 is not None:
        if params.M200 <= 0.0:
            raise ValueError(f"M200 must be positive, got {params.M200!r}.")
    elif params.v200 <= 0.0:
        raise ValueError(f"v200 must be positive, got {params.v200!r}.")
    if params.c <= 0.0:
        raise ValueError(f"c must be positive, got {params.c!r}.")
    if params.h <= 0.0:
        raise ValueError(f"h must be positive, got {params.h!r}.")
    if params.redshift <= -1.0:
        raise ValueError(f"redshift must be > -1, got {params.redshift!r}.")
    if params.omega_m < 0.0 or params.omega_l < 0.0:
        raise ValueError(
            f"omega_m and omega_l must be nonnegative, got ({params.omega_m!r}, {params.omega_l!r})."
        )
    if params.omega_m * (1.0 + params.redshift) ** 3 + params.omega_l <= 0.0:
        raise ValueError("H(z)^2 must be positive; check omega_m, omega_l, and redshift.")

    # Halo spin and mode selections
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
    nfw_norm = params.nfw_mass_norm.lower()
    if nfw_norm not in ("r200", "total"):
        raise ValueError(
            f"Unsupported nfw_mass_norm={params.nfw_mass_norm!r}; "
            "expected 'r200' or 'total'."
        )

    # Component mass budget
    for name in ("m_d", "m_b", "m_bh"):
        val = getattr(params, name)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val!r}.")
    if not (0.0 <= params.f_gas <= 1.0):
        raise ValueError(f"f_gas must be in [0, 1], got {params.f_gas!r}.")
    baryon_frac = params.m_d + params.m_b + params.m_bh
    if baryon_frac >= 1.0:
        raise ValueError(
            f"m_d + m_b + m_bh must be < 1 to leave positive dark matter halo mass, "
            f"got {baryon_frac:.6g}."
        )

    # Structural scales and cutoffs
    for name in ("r_d", "z_0", "b_scale"):
        val = getattr(params, name)
        if val <= 0.0:
            raise ValueError(f"{name} must be positive, got {val!r}.")
    for name in ("r_gas", "z_0_gas", "r_cut_star", "r_cut_gas"):
        val = getattr(params, name)
        if val is not None and val <= 0.0:
            raise ValueError(f"{name} must be positive when set, got {val!r}.")

    # Kinematics, thermodynamics, and chemistry
    if params.f_R <= 0.0:
        raise ValueError(f"f_R must be positive, got {params.f_R!r}.")
    if params.Q_lim < 0.0:
        raise ValueError(f"Q_lim must be nonnegative, got {params.Q_lim!r}.")
    if not (0.0 < params.v_esc_frac <= 1.0):
        raise ValueError(f"v_esc_frac must be in (0, 1], got {params.v_esc_frac!r}.")
    if params.gas_temp <= 0.0:
        raise ValueError(f"gas_temp must be positive, got {params.gas_temp!r}.")
    if params.gas_temp_min <= 0.0:
        raise ValueError(f"gas_temp_min must be positive, got {params.gas_temp_min!r}.")
    if params.gamma <= 1.0:
        raise ValueError(f"gamma must be > 1, got {params.gamma!r}.")
    if params.mu <= 0.0:
        raise ValueError(f"mu must be positive, got {params.mu!r}.")
    if params.n_des_ngb <= 0.0:
        raise ValueError(f"n_des_ngb must be positive, got {params.n_des_ngb!r}.")
    for name in ("gas_metallicity", "star_metallicity"):
        val = getattr(params, name)
        if val is not None and not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1] when set, got {val!r}.")

    # Particle count vs. particle mass mutual exclusion and bounds
    for comp in ("gas", "halo", "disk", "bulge"):
        n_val = getattr(params, f"n_{comp}")
        m_val = getattr(params, f"m_part_{comp}")
        if n_val is not None and m_val is not None:
            raise ValueError(
                f"Specify at most one of n_{comp} or m_part_{comp}, not both "
                f"(got n_{comp}={n_val!r}, m_part_{comp}={m_val!r})."
            )
        if n_val is not None and n_val < 0:
            raise ValueError(f"n_{comp} must be nonnegative, got {n_val!r}.")
        if m_val is not None and m_val <= 0.0:
            raise ValueError(f"m_part_{comp} must be positive, got {m_val!r}.")

    # Grid and solver parameters
    if params.n_R_grid < 8 or params.n_z_grid < 8:
        raise ValueError(
            f"n_R_grid and n_z_grid must be >= 8, got ({params.n_R_grid}, {params.n_z_grid})."
        )
    if params.n_hydro_iter is not None and params.n_hydro_iter < 1:
        raise ValueError(f"n_hydro_iter must be >= 1 when set, got {params.n_hydro_iter!r}.")
    if params.hydro_tol <= 0.0:
        raise ValueError(f"hydro_tol must be positive, got {params.hydro_tol!r}.")

    return mode, halo_method, nfw_norm


def generate_isolated_galaxy(params: GalaxyParams) -> dict:
    """
    Generate an equilibrium isolated disk galaxy IC and write it to Gadget-HDF5.

    Returns a summary dictionary containing virial quantities, realized total
    and r200-enclosed masses, stability metrics, Eddington inversion diagnostics,
    hydrostatic residuals, realized halo spin, and the midplane circular velocity curve.
    """
    t0 = time.perf_counter()
    float_dtype = np.float64 if params.double_precision else np.float32
    mode, halo_method, nfw_norm = _validate_params(params)

    target_path = Path(params.output_file)
    info_target_path = target_path.with_name(f"{target_path.stem}_info.txt")
    for out_p in (target_path, info_target_path):
        if out_p.is_dir():
            raise IsADirectoryError(f"Output path is an existing directory: {out_p}")
        if out_p.exists() and not params.overwrite:
            raise FileExistsError(
                f"Output file already exists: {out_p}. "
                "Set overwrite=True (or pass --force on the CLI) to replace it."
            )

    # 1. Virial scaling and component masses at redshift z
    Hz = hubble_at_z(params.h, params.redshift, params.omega_m, params.omega_l)
    if params.M200 is not None:
        M200 = float(params.M200)
        r200 = (G_GADGET * M200 / (100.0 * Hz**2)) ** (1.0 / 3.0)
        v200 = 10.0 * Hz * r200
    else:
        v200 = float(params.v200)
        r200 = v200 / (10.0 * Hz)
        M200 = v200**3 / (10.0 * G_GADGET * Hz)

    M_d = params.m_d * M200
    M_gas = params.f_gas * M_d
    M_star = (1.0 - params.f_gas) * M_d
    M_b = params.m_b * M200
    M_bh = params.m_bh * M200
    M_dm = M200 - M_d - M_b - M_bh

    rng = np.random.default_rng(params.seed)
    r_star = params.r_d
    r_gas = params.r_d if params.r_gas is None else params.r_gas
    r_cut_star = 10.0 * r_star if params.r_cut_star is None else params.r_cut_star
    r_cut_gas = 10.0 * r_gas if params.r_cut_gas is None else params.r_cut_gas
    z_0_gas = (0.1 * r_gas) if params.z_0_gas is None else params.z_0_gas

    r_max_bulge = 200.0 * params.b_scale
    halo = SphericalHalo(params.halo_profile, M_dm, r200, params.c, nfw_mass_norm=nfw_norm)

    def _resolve_count(comp: str, comp_mass: float) -> int:
        n_req = getattr(params, f"n_{comp}")
        m_req = getattr(params, f"m_part_{comp}")
        if m_req is not None:
            return max(1, int(round(comp_mass / m_req))) if comp_mass > 0.0 else 0
        if n_req is not None:
            if comp_mass > 0.0 and n_req == 0:
                raise ValueError(f"n_{comp} must be positive when its component has positive mass.")
            return int(n_req)
        return DEFAULT_N_PART[comp] if comp_mass > 0.0 else 0

    n_gas = _resolve_count("gas", M_gas)
    n_halo = _resolve_count("halo", halo.M_tot)
    n_disk = _resolve_count("disk", M_star)
    n_bulge = _resolve_count("bulge", M_b)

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
    hydro_resid_local = 0.0
    hydro_n_iter = 0
    hydro_converged = True
    if M_gas > 0.0 and n_gas > 0:
        if mode == "solve_z":
            # Iteration 0 in the external potential gives the broadest vertical gas extent
            # (adding gas self-gravity strictly compresses the disk vertically).
            # Precomputing the ring Green's matrix once on the active gas cells reduces
            # all subsequent iterations to millisecond matrix-vector products.
            hydro_resid = np.inf
            hydro_resid_local = np.inf
            hydro_converged = False
            max_iter = 200 if params.n_hydro_iter is None else params.n_hydro_iter
            vol_weight = 2.0 * np.pi * RR * dR[:, None] * dz[None, :]
            eps2_grid = (0.25 * np.hypot(dR[:, None], dz[None, :])) ** 2
            G_mat = None
            act_mask = None

            # Phase 1: fast iterations (using cached float32 Green's matrix when available).
            # For very tight tolerances, exit Phase 1 early once the float32 cache approaches
            # its precision floor or stalls so remaining iterations go to exact float64 polishing.
            prev_err = np.inf
            for it in range(max_iter):
                rho_target = solve_vertical_hydrostatic_gas(
                    R_grid, dz, phi_tot, M_gas, r_gas, r_cut_gas, cs2_const
                )
                hydro_resid, hydro_resid_local = _gas_hydro_residuals(
                    rho_target, rho_gas, R_grid, r_cut_gas
                )
                rho_gas = rho_target
                hydro_n_iter = it + 1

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

                cur_err = max(hydro_resid, hydro_resid_local)
                if cur_err < params.hydro_tol:
                    break
                if G_mat is not None and it >= 1:
                    if cur_err < 2e-5 or (cur_err < 1e-3 and cur_err >= 0.95 * prev_err):
                        break
                prev_err = cur_err

            # Phase 2: exact full-grid float64 potential verification and polishing.
            # Ensures that phi_tot is the exact potential of the final output rho_gas
            # and that hydro_converged / strict_convergence reflect the final exact residual.
            if G_mat is not None:
                phi_gas = axisymmetric_ring_potential(R_grid, z_grid, dR, dz, rho_gas)
                phi_tot = phi_base + phi_gas
            rho_check = solve_vertical_hydrostatic_gas(
                R_grid, dz, phi_tot, M_gas, r_gas, r_cut_gas, cs2_const
            )
            hydro_resid, hydro_resid_local = _gas_hydro_residuals(
                rho_check, rho_gas, R_grid, r_cut_gas
            )
            while max(hydro_resid, hydro_resid_local) >= params.hydro_tol and hydro_n_iter < max_iter:
                rho_gas = rho_check
                hydro_n_iter += 1
                phi_gas = axisymmetric_ring_potential(R_grid, z_grid, dR, dz, rho_gas)
                phi_tot = phi_base + phi_gas
                rho_check = solve_vertical_hydrostatic_gas(
                    R_grid, dz, phi_tot, M_gas, r_gas, r_cut_gas, cs2_const
                )
                hydro_resid, hydro_resid_local = _gas_hydro_residuals(
                    rho_check, rho_gas, R_grid, r_cut_gas
                )

            hydro_converged = max(hydro_resid, hydro_resid_local) < params.hydro_tol
            if not hydro_converged:
                limit_label = f"automatic limit ({max_iter})" if params.n_hydro_iter is None else str(max_iter)
                msg = (
                    f"Gas hydrostatic equilibrium did not converge after {limit_label} iterations "
                    f"(global_resid={hydro_resid:.3g}, local_resid={hydro_resid_local:.3g}, "
                    f"tolerance={params.hydro_tol:.3g})."
                )
                if params.strict_convergence:
                    raise RuntimeError(msg)
                warnings.warn(
                    msg + " Continuing with the current solution.",
                    RuntimeWarning,
                    stacklevel=2,
                )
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

    r_1d_max = max(halo.r_max, r_max_bulge, r_max_grid) * 20.0
    r_1d = np.geomspace(1e-4 * min(r_star, halo.a, params.b_scale), r_1d_max, 2048)
    phi_bar_1d = spherical_average_potential(
        r_1d, R_grid, z_grid, phi_disk_tot, phi_sph_fn, M_star + M_gas
    )

    # 5. Solve kinematics for disk, gas, and optional Jeans halo
    if halo_method == "jeans":
        rho_dm = halo.density(r_sph)
        sig_z2_dm, vphi2_dm = compute_jeans_moments(R_grid, z_grid, dphi_dR, dphi_dz, rho_dm)

    Q_star_min = np.nan
    if M_star > 0.0 and n_disk > 0:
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
        valid_star_R = np.max(rho_star, axis=1) > 0.0
        R_star_valid = R_grid[valid_star_R]
        p_R_sub = rho_star[valid_star_R] * sig_R2_d[valid_star_R]
        edge_ord_s = 2 if len(R_star_valid) >= 3 else 1
        dp_R_sub = np.gradient(p_R_sub, R_star_valid, axis=0, edge_order=edge_ord_s)
        vc2_sub = np.maximum(R_star_valid[:, None] * dphi_dR[valid_star_R], 0.0)
        vphi_mean2_sub = (
            vc2_sub
            + sig_R2_d[valid_star_R]
            - sig_phi2_d[valid_star_R]
            + (R_star_valid[:, None] / np.maximum(rho_star[valid_star_R], 1e-30)) * dp_R_sub
        )
        vphi_mean_d_sub = np.sqrt(np.clip(vphi_mean2_sub, 0.0, vc2_sub))

    Q_gas_min = np.nan
    T_gas_med_K = params.gas_temp
    if M_gas > 0.0 and n_gas > 0:
        if mode == "solve_temp":
            P_gas_grid, cs2_gas_grid = solve_vertical_hydrostatic_pressure(
                z_grid, dphi_dz, rho_gas, cs2_min
            )
            u_gas_grid = cs2_gas_grid / (params.gamma - 1.0)
        else:
            cs2_gas_grid = np.full_like(rho_gas, cs2_const)
            P_gas_grid = rho_gas * cs2_const
            u_gas_grid = np.full_like(rho_gas, cs2_const / (params.gamma - 1.0))

        valid_gas_R = np.max(rho_gas, axis=1) > 0.0
        R_gas_valid = R_grid[valid_gas_R]
        if mode == "fixed":
            dP_over_rho_gas_sub = np.zeros_like(rho_gas[valid_gas_R])
        else:
            edge_ord_g = 2 if len(R_gas_valid) >= 3 else 1
            dP_dR_sub = np.gradient(P_gas_grid[valid_gas_R], R_gas_valid, axis=0, edge_order=edge_ord_g)
            dP_over_rho_gas_sub = dP_dR_sub / np.maximum(rho_gas[valid_gas_R], 1e-30)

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

    def interp2d_clamped(R_sub: np.ndarray, field_sub: np.ndarray, pts: np.ndarray) -> np.ndarray:
        pts_c = np.column_stack((
            np.clip(pts[:, 0], R_sub[0], R_sub[-1]),
            np.clip(pts[:, 1], z_grid[0], z_grid[-1]),
        ))
        return RegularGridInterpolator(
            (R_sub, z_grid), field_sub, bounds_error=False, fill_value=None
        )(pts_c)

    particles: dict[int, dict[str, np.ndarray]] = {}
    has_metals = (params.gas_metallicity is not None) or (params.star_metallicity is not None)
    eddington_diag: dict[str, float | int] = {
        "median_rel_err": 0.0,
        "p95_rel_err": 0.0,
        "max_rel_err": 0.0,
        "frac_gt_5pct": 0.0,
        "frac_gt_10pct": 0.0,
        "frac_negative_fE": 0.0,
        "n_fallback_uniform": 0,
    }
    bulge_eddington_diag: dict[str, float | int] = dict(eddington_diag)
    halo_lambda_actual = 0.0
    halo_spin_eff = params.halo_spin_frac

    # 6. Sample particle positions, velocities, and thermodynamic fields
    if n_halo > 0 and M_dm > 0.0:
        pos = halo.sample_positions(rng, n_halo)
        m_dm_part = halo.M_tot / n_halo
        if halo_method == "eddington":
            vel, eddington_diag, halo_lambda_actual, halo_spin_eff = sample_eddington_velocities(
                rng,
                pos,
                halo.eddington_density,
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
                    rng, np.zeros(n_halo), sig_rz, np.sqrt(vphi2), sig_rz, v_esc, params.v_esc_frac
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
            "Masses": np.full(n_halo, m_dm_part, dtype=float_dtype),
        }

    if n_disk > 0 and M_star > 0.0:
        pos = sample_sech2_disk_positions(rng, n_disk, r_star, params.z_0, r_cut_star)
        pts = np.column_stack((np.hypot(pos[:, 0], pos[:, 1]), np.abs(pos[:, 2])))
        sig_R = np.sqrt(np.maximum(interp2d_clamped(R_star_valid, sig_R2_d[valid_star_R], pts), 0.0))
        sig_z = np.sqrt(np.maximum(interp2d_clamped(R_star_valid, sig_z2_d[valid_star_R], pts), 0.0))
        sig_phi = np.sqrt(np.maximum(interp2d_clamped(R_star_valid, sig_phi2_d[valid_star_R], pts), 0.0))
        vphi_m = np.maximum(interp2d_clamped(R_star_valid, vphi_mean_d_sub, pts), 0.0)
        v_esc = interp2d(v_esc_grid, pts)

        v_R, v_phi, v_z = sample_bound_gaussian_cyl_vel(
            rng, vphi_m, sig_R, sig_phi, sig_z, v_esc, params.v_esc_frac
        )
        vel = cylindrical_to_cartesian_vel(pos, v_R, v_phi, v_z)
        d_star = {
            "Coordinates": pos.astype(float_dtype),
            "Velocities": vel.astype(float_dtype),
            "Masses": np.full(n_disk, M_star / n_disk, dtype=float_dtype),
        }
        if params.star_metallicity is not None:
            d_star["Metallicity"] = np.full(n_disk, params.star_metallicity, dtype=float_dtype)
        particles[2] = d_star

    if n_bulge > 0 and M_b > 0.0:
        pos = sample_hernquist_positions(rng, n_bulge, params.b_scale, r_max_bulge)
        vel, bulge_eddington_diag, _, _ = sample_eddington_velocities(
            rng,
            pos,
            lambda r: truncated_hernquist_density(r, M_b, params.b_scale, r_max_bulge, clip_outer=False),
            r_1d,
            phi_bar_1d,
            m_part=M_b / n_bulge,
        )
        d_bulge = {
            "Coordinates": pos.astype(float_dtype),
            "Velocities": vel.astype(float_dtype),
            "Masses": np.full(n_bulge, M_b / n_bulge, dtype=float_dtype),
        }
        if params.star_metallicity is not None:
            d_bulge["Metallicity"] = np.full(n_bulge, params.star_metallicity, dtype=float_dtype)
        particles[3] = d_bulge

    if n_gas > 0 and M_gas > 0.0:
        if mode == "solve_z":
            pos = sample_gas_disk_positions_vectorized(
                rng, n_gas, r_gas, r_cut_gas, R_grid, z_edges, dz, rho_gas
            )
        else:
            pos = sample_sech2_disk_positions(rng, n_gas, r_gas, z_0_gas, r_cut_gas)

        R_p = np.hypot(pos[:, 0], pos[:, 1])
        pts = np.column_stack((R_p, np.abs(pos[:, 2])))
        dphi_dR_p = interp2d(dphi_dR, pts)
        dP_over_rho_p = interp2d_clamped(R_gas_valid, dP_over_rho_gas_sub, pts)
        v_phi = np.sqrt(np.maximum(R_p * (dphi_dR_p + dP_over_rho_p), 0.0))
        v_esc = interp2d(v_esc_grid, pts)
        v_phi = np.minimum(v_phi, params.v_esc_frac * v_esc)
        zeros = np.zeros(n_gas)
        vel = cylindrical_to_cartesian_vel(pos, zeros, v_phi, zeros)

        if mode == "solve_temp":
            u_min = cs2_min / (params.gamma - 1.0)
            u_part = np.maximum(interp2d_clamped(R_gas_valid, u_gas_grid[valid_gas_R], pts), u_min)
            T_gas_med_K = float(np.median(cs2_to_temp(u_part * (params.gamma - 1.0), params.mu)))
        else:
            u_part = np.full(n_gas, cs2_const / (params.gamma - 1.0))

        m_gas_part = M_gas / n_gas
        d_gas = {
            "Coordinates": pos.astype(float_dtype),
            "Velocities": vel.astype(float_dtype),
            "Masses": np.full(n_gas, m_gas_part, dtype=float_dtype),
            "InternalEnergy": u_part.astype(float_dtype),
        }
        if params.gas_metallicity is not None:
            d_gas["Metallicity"] = np.full(n_gas, params.gas_metallicity, dtype=float_dtype)
        if params.write_smoothing_length:
            rho_p = np.maximum(interp2d_clamped(R_gas_valid, rho_gas[valid_gas_R], pts), 1e-12)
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
    #    from offsetting the thin disk, and measure realized total / r200-enclosed masses.
    M_tot_realized = 0.0
    M_enc_r200_realized = 0.0
    for ptype, d in particles.items():
        m = d["Masses"].astype(np.float64)
        pos64 = d["Coordinates"].astype(np.float64)
        if ptype != 5 and len(m) > 1:
            m_sum = m.sum()
            com_pos = (m[:, None] * pos64).sum(axis=0) / m_sum
            com_vel = (m[:, None] * d["Velocities"].astype(np.float64)).sum(axis=0) / m_sum
            pos64 = pos64 - com_pos
            d["Coordinates"] = pos64.astype(float_dtype)
            d["Velocities"] = (d["Velocities"].astype(np.float64) - com_vel).astype(float_dtype)
        M_tot_realized += float(m.sum())
        r_p = np.linalg.norm(pos64, axis=1)
        M_enc_r200_realized += float(m[r_p <= r200].sum())

    # 8. Prepare summary metadata and write Gadget-HDF5 + *_info.txt

    def _comp_summary(ptype: int) -> dict[str, int | float]:
        if ptype not in particles or len(particles[ptype]["Masses"]) == 0:
            return {"n_part": 0, "mass_1e10Msun": 0.0, "m_part_1e10Msun": 0.0, "m_part_Msun": 0.0}
        m_arr = particles[ptype]["Masses"].astype(np.float64)
        n_p = int(len(m_arr))
        m_tot_c = float(m_arr.sum())
        m_one = m_tot_c / n_p
        return {
            "n_part": n_p,
            "mass_1e10Msun": m_tot_c,
            "m_part_1e10Msun": m_one,
            "m_part_Msun": m_one * 1.0e10,
        }

    components_info = {
        "gas": _comp_summary(0),
        "halo": _comp_summary(1),
        "disk": _comp_summary(2),
        "bulge": _comp_summary(3),
        "bh": _comp_summary(5),
    }
    n_part_total = sum(int(c["n_part"]) for c in components_info.values())

    v_circ_mid = np.sqrt(np.maximum(R_grid * dphi_dR[:, 0], 0.0))
    info = {
        "elapsed_s": time.perf_counter() - t0,
        "halo_profile": halo.profile,
        "nfw_mass_norm": nfw_norm,
        "gas_vertical_mode": mode,
        "halo_vel_method": halo_method,
        "halo_lambda_actual": halo_lambda_actual,
        "halo_spin_frac_eff": halo_spin_eff,
        "eddington_rho_err": float(eddington_diag["median_rel_err"]),
        "eddington_diag": eddington_diag,
        "bulge_eddington_diag": bulge_eddington_diag,
        "r200_kpc": r200,
        "M200_1e10Msun": M200,
        "M_tot_1e10Msun": M_tot_realized,
        "M_enc_r200_1e10Msun": M_enc_r200_realized,
        "M_enc_r200_frac": M_enc_r200_realized / M200,
        "M_dm_tot_1e10Msun": halo.M_tot,
        "M_dm_enc_r200_1e10Msun": halo.M_enc_r200,
        "v200_kms": v200,
        "a_halo_kpc": halo.a,
        "r_max_halo_kpc": halo.r_max,
        "r_star_kpc": r_star,
        "r_cut_star_kpc": r_cut_star,
        "r_gas_kpc": r_gas,
        "z_0_gas_kpc": z_0_gas,
        "r_cut_gas_kpc": r_cut_gas,
        "r_max_bulge_kpc": r_max_bulge,
        "T_gas_med_K": T_gas_med_K,
        "hydro_n_iter": hydro_n_iter,
        "hydro_converged": hydro_converged,
        "hydro_resid": hydro_resid,
        "hydro_resid_local": hydro_resid_local,
        "Q_star_min": Q_star_min,
        "Q_gas_min": Q_gas_min,
        "v_circ_max_kms": float(np.max(v_circ_mid)),
        "n_part_total": n_part_total,
        "components": components_info,
        "R_grid": R_grid,
        "v_circ_midplane": v_circ_mid,
    }
    write_gadget_hdf5(
        params.output_file,
        particles,
        double_precision=params.double_precision,
        long_ids=params.long_ids,
        has_metals=has_metals,
    )
    info_path = write_galaxy_info_file(params.output_file, params, info)
    info["info_file"] = str(info_path)
    return info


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
        "-f", "--force", action="store_true",
        help="Allow overwriting existing HDF5 and *_info.txt output files.",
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
    if args.force:
        overrides["overwrite"] = True

    cfg = GalaxyParams(**overrides)
    try:
        info = generate_isolated_galaxy(cfg)
    except (ValueError, RuntimeError, FileExistsError, IsADirectoryError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    ed = info["eddington_diag"]
    comps = info["components"]
    print(
        f"Wrote {cfg.output_file} and {info['info_file']} in {info['elapsed_s']:.2f} s "
        f"(halo: {info['halo_profile']}/{info['halo_vel_method']}, gas: {info['gas_vertical_mode']})"
    )
    print(
        f"  M200_ref = {info['M200_1e10Msun']:.3g}e10 Msun, "
        f"M_tot = {info['M_tot_1e10Msun']:.3g}e10 Msun, "
        f"M(<r200) = {info['M_enc_r200_1e10Msun']:.3g}e10 Msun ({100.0 * info['M_enc_r200_frac']:.1f}% of M200_ref)"
    )
    print(
        f"  Particles (total {info['n_part_total']:,}): "
        f"halo={comps['halo']['n_part']:,} ({comps['halo']['m_part_Msun']:.3g} Msun), "
        f"disk={comps['disk']['n_part']:,} ({comps['disk']['m_part_Msun']:.3g} Msun), "
        f"gas={comps['gas']['n_part']:,} ({comps['gas']['m_part_Msun']:.3g} Msun), "
        f"bulge={comps['bulge']['n_part']:,} ({comps['bulge']['m_part_Msun']:.3g} Msun)"
    )
    print(
        f"  r200 = {info['r200_kpc']:.2f} kpc, "
        f"v200 = {info['v200_kms']:.1f} km/s, "
        f"v_c,max = {info['v_circ_max_kms']:.1f} km/s"
    )
    print(
        f"  Q_star,min = {info['Q_star_min']:.2f}, "
        f"Q_gas,min = {info['Q_gas_min']:.2f}, "
        f"T_gas,med = {info['T_gas_med_K']:.0f} K, "
        f"hydro: {info['hydro_n_iter']} iters, resid = {info['hydro_resid']:.2e} (local {info['hydro_resid_local']:.2e})"
    )
    print(
        f"  lambda_P = {info['halo_lambda_actual']:.4f} (s={info['halo_spin_frac_eff']:.3f}), "
        f"eddington_err: med={ed['median_rel_err']:.2e}, p95={ed['p95_rel_err']:.2e}, "
        f">10%={100.0 * ed['frac_gt_10pct']:.2f}%, neg_fE={100.0 * ed['frac_negative_fE']:.2f}%, "
        f"fallback={ed['n_fallback_uniform']}"
    )


if __name__ == "__main__":
    main()