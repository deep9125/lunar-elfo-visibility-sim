"""Gimbal pointing model in a Moon-centered local orbital frame."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from config import (
    PITCH_MAX_DEG,
    PITCH_MIN_DEG,
    ROLL_MAX_DEG,
    ROLL_MIN_DEG,
    VALID_POINTING_MODES,
    PointingMode,
)
from orbits import OrbitalElements


def validate_gimbal_angles(
    pitch_deg: np.ndarray,
    roll_deg: np.ndarray,
    pitch_min_deg: float = PITCH_MIN_DEG,
    pitch_max_deg: float = PITCH_MAX_DEG,
    roll_min_deg: float = ROLL_MIN_DEG,
    roll_max_deg: float = ROLL_MAX_DEG,
) -> None:
    """Validate that pitch and roll arrays stay within mechanical gimbal limits."""
    if not np.all(np.isfinite(pitch_deg)):
        raise ValueError("pitch_deg contains non-finite values.")
    if not np.all(np.isfinite(roll_deg)):
        raise ValueError("roll_deg contains non-finite values.")

    if np.any((pitch_deg < pitch_min_deg) | (pitch_deg > pitch_max_deg)):
        bad = pitch_deg[(pitch_deg < pitch_min_deg) | (pitch_deg > pitch_max_deg)]
        raise ValueError(
            f"pitch_deg out of allowed bounds [{pitch_min_deg}, {pitch_max_deg}] deg: {bad.tolist()}"
        )
    if np.any((roll_deg < roll_min_deg) | (roll_deg > roll_max_deg)):
        bad = roll_deg[(roll_deg < roll_min_deg) | (roll_deg > roll_max_deg)]
        raise ValueError(
            f"roll_deg out of allowed bounds [{roll_min_deg}, {roll_max_deg}] deg: {bad.tolist()}"
        )


def resolve_satellite_gimbal_angles(
    satellites: Sequence[OrbitalElements] | None = None,
    num_satellites: int | None = None,
    pitch_deg: Sequence[float] | float | None = None,
    roll_deg: Sequence[float] | float | None = None,
    default_pitch_deg: float = 0.0,
    default_roll_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve per-satellite pitch and roll arrays (shape (N,)) from Excel elements or config."""
    if satellites is not None:
        n_sats = len(satellites)
    elif num_satellites is not None:
        n_sats = num_satellites
    else:
        raise ValueError("Either satellites or num_satellites must be provided.")

    def _resolve_one(
        override: Sequence[float] | float | None,
        sat_attr: str,
        default_val: float,
    ) -> np.ndarray:
        if override is not None:
            arr = np.asarray(override, dtype=np.float64)
            if arr.ndim == 0:
                return np.full(n_sats, float(arr), dtype=np.float64)
            if arr.shape != (n_sats,):
                raise ValueError(f"Expected shape ({n_sats},) for {sat_attr}, got {arr.shape}")
            return arr
        if satellites is not None:
            return np.array(
                [
                    float(getattr(s, sat_attr)) if getattr(s, sat_attr) is not None else float(default_val)
                    for s in satellites
                ],
                dtype=np.float64,
            )
        return np.full(n_sats, float(default_val), dtype=np.float64)

    pitch_arr = _resolve_one(pitch_deg, "pitch_deg", default_pitch_deg)
    roll_arr = _resolve_one(roll_deg, "roll_deg", default_roll_deg)
    validate_gimbal_angles(pitch_arr, roll_arr)
    return pitch_arr, roll_arr


def _normalize_vectors(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(vec, axis=-1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    return vec / safe_norms


def compute_local_gimbal_frames(
    positions_km: np.ndarray,
    velocities_km_s: np.ndarray,
    pointing_mode: PointingMode = "along_track",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct right-handed local orbital gimbal frames (u_roll, u_pitch, b0) of shape (..., 3).

    Frame convention:
      Let r_hat = r / ||r|| (radial outward from Moon center) and
          h_hat = (r x v) / ||r x v|| (orbital angular momentum / cross-track normal).

      - pointing_mode == "nadir":
          b0      = -r_hat                (nadir)
          u_pitch = -h_hat                (pitch tilts forward/aft in orbital plane)
          u_roll  = u_pitch x b0          (along-track horizontal; roll tilts cross-track)

      - pointing_mode == "along_track":
          b0      = v / ||v||             (velocity vector)
          u_pitch = -h_hat                (pitch tilts toward zenith/nadir in orbital plane)
          u_roll  = u_pitch x b0          (in-plane co-normal; roll tilts cross-track)

      - pointing_mode == "cross_track":
          b0      = h_hat                 (orbit normal)
          u_pitch = normalize(h_hat x r_hat)  (in-plane transverse; pitch tilts toward radial/nadir)
          u_roll  = u_pitch x b0          (radial outward; roll tilts along-track)

    In every mode, (u_roll, u_pitch, b0) forms a right-handed orthonormal triad:
    u_roll x u_pitch = b0.
    """
    if pointing_mode not in VALID_POINTING_MODES:
        raise ValueError(
            f"Unsupported pointing_mode '{pointing_mode}'. Valid modes: {VALID_POINTING_MODES}"
        )

    pos = np.asarray(positions_km, dtype=np.float64)
    vel = np.asarray(velocities_km_s, dtype=np.float64)
    if pos.shape != vel.shape or pos.shape[-1] != 3:
        raise ValueError(f"positions and velocities must have matching shape (..., 3), got {pos.shape} vs {vel.shape}")

    r_hat = _normalize_vectors(pos)
    v_hat = _normalize_vectors(vel)
    h_vec = np.cross(pos, vel)
    h_hat = _normalize_vectors(h_vec)

    if pointing_mode == "nadir":
        b0 = -r_hat
        u_pitch = -h_hat
        u_roll = _normalize_vectors(np.cross(u_pitch, b0))
    elif pointing_mode == "along_track":
        b0 = v_hat
        u_pitch = -h_hat
        u_roll = _normalize_vectors(np.cross(u_pitch, b0))
    else:  # cross_track
        b0 = h_hat
        u_pitch = _normalize_vectors(np.cross(h_hat, r_hat))
        u_roll = _normalize_vectors(np.cross(u_pitch, b0))

    return u_roll, u_pitch, b0


def compute_boresights(
    positions_km: np.ndarray,
    velocities_km_s: np.ndarray,
    pointing_mode: PointingMode = "along_track",
    pitch_deg: np.ndarray | float = 0.0,
    roll_deg: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Compute unit boresight vectors of shape (T, N, 3) (or (N, 3) if 2D input).

    Applies pitch (rotation about u_pitch) followed by roll (rotation about u_roll):
      b_local = [sin(pitch), -sin(roll) * cos(pitch), cos(roll) * cos(pitch)]
      b_world = b_local[..., 0]*u_roll + b_local[..., 1]*u_pitch + b_local[..., 2]*b0
    """
    pos = np.asarray(positions_km, dtype=np.float64)
    vel = np.asarray(velocities_km_s, dtype=np.float64)

    pitch_arr = np.asarray(pitch_deg, dtype=np.float64)
    roll_arr = np.asarray(roll_deg, dtype=np.float64)
    validate_gimbal_angles(pitch_arr, roll_arr)

    u_roll, u_pitch, b0 = compute_local_gimbal_frames(pos, vel, pointing_mode=pointing_mode)

    pitch_rad = np.radians(pitch_arr)
    roll_rad = np.radians(roll_arr)

    # Broadcast (N,) or scalar across (T, N) when pos is 3D
    if pos.ndim == 3:
        if pitch_rad.ndim == 1:
            pitch_rad = pitch_rad[None, :]
        if roll_rad.ndim == 1:
            roll_rad = roll_rad[None, :]

    sin_p, cos_p = np.sin(pitch_rad), np.cos(pitch_rad)
    sin_r, cos_r = np.sin(roll_rad), np.cos(roll_rad)

    c_roll = sin_p[..., None]
    c_pitch = (-sin_r * cos_p)[..., None]
    c_b0 = (cos_r * cos_p)[..., None]

    boresights = c_roll * u_roll + c_pitch * u_pitch + c_b0 * b0
    return _normalize_vectors(boresights)
