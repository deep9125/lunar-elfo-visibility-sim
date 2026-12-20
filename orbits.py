"""Pure NumPy Keplerian orbit propagator for Moon-centered elliptical orbits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from config import MU_MOON


@dataclass(frozen=True)
class OrbitalElements:
    """Classical Keplerian elements for a single satellite around the Moon."""

    semi_major_axis_km: float
    eccentricity: float
    inclination_deg: float
    raan_deg: float
    argument_of_perilune_deg: float
    mean_anomaly_deg: float
    pitch_deg: float | None = None
    roll_deg: float | None = None
    name: str | None = None


@dataclass(frozen=True)
class Ephemeris:
    """Propagated Moon-centered inertial state history."""

    times_sec: np.ndarray  # shape (T,)
    positions_km: np.ndarray  # shape (T, N, 3)
    velocities_km_s: np.ndarray  # shape (T, N, 3)


class OrbitPropagator(Protocol):
    """Modular propagator interface so higher-fidelity or external ephemeris can plug in."""

    def propagate(
        self,
        satellites: Sequence[OrbitalElements],
        times_sec: np.ndarray,
    ) -> Ephemeris:
        """Return Moon-centered positions (T, N, 3) [km] and velocities (T, N, 3) [km/s]."""
        ...


def solve_kepler_elliptical(
    mean_anomaly_rad: np.ndarray,
    eccentricity: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 30,
) -> np.ndarray:
    """Solve M = E - e * sin(E) for elliptical orbits (0 <= e < 1) via Newton-Raphson."""
    M = np.mod(mean_anomaly_rad, 2.0 * np.pi)
    e = np.asarray(eccentricity, dtype=np.float64)

    # Good initial guess across low and high eccentricities
    E = np.where(e < 0.8, M + e * np.sin(M) + 0.5 * (e ** 2) * np.sin(2.0 * M), np.pi)
    # Broadcast e if needed
    e_b = np.broadcast_to(e, M.shape)

    for _ in range(max_iter):
        sin_E = np.sin(E)
        cos_E = np.cos(E)
        f = E - e_b * sin_E - M
        f_prime = 1.0 - e_b * cos_E
        delta = f / f_prime
        E = E - delta
        if np.max(np.abs(delta)) < tol:
            break

    return E


class KeplerianPropagator:
    """Two-body pure NumPy Keplerian propagator in the Moon-centered inertial frame."""

    def __init__(self, mu_moon_km3_s2: float = MU_MOON) -> None:
        if mu_moon_km3_s2 <= 0.0:
            raise ValueError(f"mu_moon_km3_s2 must be positive, got {mu_moon_km3_s2}")
        self.mu = float(mu_moon_km3_s2)

    def propagate(
        self,
        satellites: Sequence[OrbitalElements],
        times_sec: np.ndarray,
    ) -> Ephemeris:
        """Propagate all satellites over times_sec.

        Returns Ephemeris with:
          - positions_km: shape (T, N, 3)
          - velocities_km_s: shape (T, N, 3)
        """
        if len(satellites) == 0:
            raise ValueError("satellites must be non-empty.")

        t = np.asarray(times_sec, dtype=np.float64)
        if t.ndim != 1:
            raise ValueError(f"times_sec must be 1D, got shape {t.shape}")

        a = np.array([s.semi_major_axis_km for s in satellites], dtype=np.float64)
        e = np.array([s.eccentricity for s in satellites], dtype=np.float64)
        inc = np.radians([s.inclination_deg for s in satellites])
        raan = np.radians([s.raan_deg for s in satellites])
        argp = np.radians([s.argument_of_perilune_deg for s in satellites])
        m0 = np.radians([s.mean_anomaly_deg for s in satellites])

        if np.any(a <= 0.0):
            raise ValueError("All semi-major axes must be positive.")
        if np.any((e < 0.0) | (e >= 1.0)):
            raise ValueError("KeplerianPropagator supports elliptical orbits with 0 <= e < 1.")

        # Mean motion n [rad/s], shape (N,)
        n = np.sqrt(self.mu / (a ** 3))

        # Mean anomaly M(t), shape (T, N)
        M = m0[None, :] + t[:, None] * n[None, :]

        # Eccentric anomaly E(t), shape (T, N)
        E = solve_kepler_elliptical(M, e[None, :])

        cos_E = np.cos(E)
        sin_E = np.sin(E)
        sqrt_1_e2 = np.sqrt(1.0 - e ** 2)  # (N,)

        # Orbital radius r(t), shape (T, N)
        r = a[None, :] * (1.0 - e[None, :] * cos_E)

        # Perifocal (PQW) coordinates and velocities, shape (T, N)
        x_p = a[None, :] * (cos_E - e[None, :])
        y_p = a[None, :] * sqrt_1_e2[None, :] * sin_E

        v_factor = np.sqrt(self.mu * a)[None, :] / r
        vx_p = -v_factor * sin_E
        vy_p = v_factor * sqrt_1_e2[None, :] * cos_E

        # Perifocal unit basis vectors P and Q expressed in Moon-centered inertial frame, shape (N, 3)
        cos_O, sin_O = np.cos(raan), np.sin(raan)
        cos_w, sin_w = np.cos(argp), np.sin(argp)
        cos_i, sin_i = np.cos(inc), np.sin(inc)

        P = np.stack(
            [
                cos_O * cos_w - sin_O * sin_w * cos_i,
                sin_O * cos_w + cos_O * sin_w * cos_i,
                sin_w * sin_i,
            ],
            axis=-1,
        )
        Q = np.stack(
            [
                -cos_O * sin_w - sin_O * cos_w * cos_i,
                -sin_O * sin_w + cos_O * cos_w * cos_i,
                cos_w * sin_i,
            ],
            axis=-1,
        )

        # Rotate into 3D Moon-centered inertial coordinates: shape (T, N, 3)
        positions_km = x_p[..., None] * P[None, :, :] + y_p[..., None] * Q[None, :, :]
        velocities_km_s = vx_p[..., None] * P[None, :, :] + vy_p[..., None] * Q[None, :, :]

        return Ephemeris(
            times_sec=t,
            positions_km=positions_km,
            velocities_km_s=velocities_km_s,
        )


def propagate_keplerian(
    satellites: Sequence[OrbitalElements],
    dt_sec: float,
    total_steps: int,
    mu_moon_km3_s2: float = MU_MOON,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience helper returning (positions_km, velocities_km_s) with shape (T, N, 3)."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if dt_sec < 0.0:
        raise ValueError(f"dt_sec must be non-negative, got {dt_sec}")

    times_sec = np.arange(total_steps, dtype=np.float64) * float(dt_sec)
    ephemeris = KeplerianPropagator(mu_moon_km3_s2=mu_moon_km3_s2).propagate(satellites, times_sec)
    return ephemeris.positions_km, ephemeris.velocities_km_s
