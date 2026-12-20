"""Vectorized directed inter-satellite visibility and lunar occlusion checks."""

from __future__ import annotations

import numpy as np

from config import R_M

# Visibility status codes
STATUS_SELF: int = 0
STATUS_VISIBLE: int = 1
STATUS_BLOCKED_BY_MOON: int = 2
STATUS_OUT_OF_RANGE: int = 3
STATUS_OUTSIDE_FOV: int = 4

STATUS_LABELS: dict[int, str] = {
    STATUS_SELF: "self",
    STATUS_VISIBLE: "visible",
    STATUS_BLOCKED_BY_MOON: "blocked by Moon",
    STATUS_OUT_OF_RANGE: "out of range",
    STATUS_OUTSIDE_FOV: "outside gimbal FOV",
}


def compute_visibility_step(
    positions_km: np.ndarray,
    boresights: np.ndarray,
    r_max_km: float,
    theta_max_deg: float,
    moon_radius_km: float = R_M,
    h_atm_km: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute directed (N, N) visibility and diagnostic status matrices for a single time step.

    Checks for each ordered pair (i -> j), i != j:
      a) Range: d <= r_max_km
      b) Moon occlusion on finite segment p_i -> p_j:
           v = p_j - p_i
           u = clip(-(p_i . v) / (v . v), 0.0, 1.0)
           closest = p_i + u * v
           clear_los = ||closest|| > (moon_radius_km + h_atm_km)
      c) Gimbal cone of satellite i:
           dot(b_i, v / d) >= cos(radians(theta_max_deg))

    Diagnostic status priority (for i != j):
      1. blocked by Moon (2)
      2. out of range (3)
      3. outside gimbal FOV (4)
      4. visible (1)
    """
    pos = np.asarray(positions_km, dtype=np.float64)
    b = np.asarray(boresights, dtype=np.float64)

    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions_km must have shape (N, 3), got {pos.shape}")
    if b.shape != pos.shape:
        raise ValueError(f"boresights must have shape {pos.shape}, got {b.shape}")
    if r_max_km < 0.0:
        raise ValueError(f"r_max_km must be non-negative, got {r_max_km}")
    if not (0.0 <= theta_max_deg <= 180.0):
        raise ValueError(f"theta_max_deg must be in [0, 180], got {theta_max_deg}")

    n_sats = pos.shape[0]
    if n_sats == 0:
        raise ValueError("positions_km must contain at least one satellite.")

    # Pairwise displacement vectors v[i, j] = p_j - p_i, shape (N, N, 3)
    p_i = pos[:, None, :]
    p_j = pos[None, :, :]
    v = p_j - p_i

    vv = np.sum(v * v, axis=-1)  # (N, N)
    d = np.sqrt(vv)

    # Guard zero-length vectors on diagonal or coincident positions
    safe_vv = np.where(vv > 0.0, vv, 1.0)
    safe_d = np.where(d > 0.0, d, 1.0)

    # a) Range check
    in_range = d <= float(r_max_km)

    # b) Lunar occlusion check on finite segment p_i -> p_j
    p_dot_v = np.sum(p_i * v, axis=-1)
    u = np.clip(-p_dot_v / safe_vv, 0.0, 1.0)
    closest = p_i + u[..., None] * v
    closest_dist = np.linalg.norm(closest, axis=-1)
    effective_moon_radius = float(moon_radius_km) + float(h_atm_km)
    clear_los = closest_dist > effective_moon_radius

    # c) Directed gimbal FOV check using satellite i's boresight b_i
    v_hat = v / safe_d[..., None]
    b_norm = b / np.where(np.linalg.norm(b, axis=-1, keepdims=True) > 0.0, np.linalg.norm(b, axis=-1, keepdims=True), 1.0)
    cos_angle = np.sum(b_norm[:, None, :] * v_hat, axis=-1)
    cos_limit = np.cos(np.radians(float(theta_max_deg)))
    # Allow tiny floating-point tolerance at exact boundary while preserving strict geometry
    in_fov = (d > 0.0) & (cos_angle >= cos_limit - 1e-12)

    off_diag = ~np.eye(n_sats, dtype=bool)
    visible = off_diag & clear_los & in_range & in_fov

    status = np.full((n_sats, n_sats), STATUS_SELF, dtype=np.uint8)
    # Assign in reverse priority order or explicitly masked by priority:
    # Priority: Moon occlusion (2) -> Range (3) -> Gimbal FOV (4) -> Visible (1)
    blocked = off_diag & (~clear_los)
    out_of_range = off_diag & clear_los & (~in_range)
    outside_fov = off_diag & clear_los & in_range & (~in_fov)

    status[blocked] = STATUS_BLOCKED_BY_MOON
    status[out_of_range] = STATUS_OUT_OF_RANGE
    status[outside_fov] = STATUS_OUTSIDE_FOV
    status[visible] = STATUS_VISIBLE

    M = visible.astype(np.uint8)
    np.fill_diagonal(M, 0)
    np.fill_diagonal(status, STATUS_SELF)
    return M, status


def compute_visibility_batch(
    positions_km: np.ndarray,
    boresights: np.ndarray,
    r_max_km: float,
    theta_max_deg: float,
    moon_radius_km: float = R_M,
    h_atm_km: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized batch computation returning (M, status) with shape (T, N, N) and dtype uint8."""
    pos = np.asarray(positions_km, dtype=np.float64)
    b = np.asarray(boresights, dtype=np.float64)

    if pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError(f"positions_km must have shape (T, N, 3), got {pos.shape}")
    if b.shape != pos.shape:
        raise ValueError(f"boresights must have shape {pos.shape}, got {b.shape}")
    if r_max_km < 0.0:
        raise ValueError(f"r_max_km must be non-negative, got {r_max_km}")
    if not (0.0 <= theta_max_deg <= 180.0):
        raise ValueError(f"theta_max_deg must be in [0, 180], got {theta_max_deg}")

    t_steps, n_sats, _ = pos.shape
    if t_steps == 0 or n_sats == 0:
        raise ValueError(f"positions_km must have positive T and N, got {pos.shape}")

    p_i = pos[:, :, None, :]  # (T, N, 1, 3)
    p_j = pos[:, None, :, :]  # (T, 1, N, 3)
    v = p_j - p_i  # (T, N, N, 3)

    vv = np.sum(v * v, axis=-1)
    d = np.sqrt(vv)
    safe_vv = np.where(vv > 0.0, vv, 1.0)
    safe_d = np.where(d > 0.0, d, 1.0)

    in_range = d <= float(r_max_km)

    p_dot_v = np.sum(p_i * v, axis=-1)
    u = np.clip(-p_dot_v / safe_vv, 0.0, 1.0)
    closest = p_i + u[..., None] * v
    closest_dist = np.linalg.norm(closest, axis=-1)
    effective_moon_radius = float(moon_radius_km) + float(h_atm_km)
    clear_los = closest_dist > effective_moon_radius

    v_hat = v / safe_d[..., None]
    b_norms = np.linalg.norm(b, axis=-1, keepdims=True)
    b_norm = b / np.where(b_norms > 0.0, b_norms, 1.0)
    cos_angle = np.sum(b_norm[:, :, None, :] * v_hat, axis=-1)
    cos_limit = np.cos(np.radians(float(theta_max_deg)))
    in_fov = (d > 0.0) & (cos_angle >= cos_limit - 1e-12)

    off_diag = ~np.eye(n_sats, dtype=bool)[None, :, :]
    visible = off_diag & clear_los & in_range & in_fov

    status = np.full((t_steps, n_sats, n_sats), STATUS_SELF, dtype=np.uint8)
    status[off_diag & (~clear_los)] = STATUS_BLOCKED_BY_MOON
    status[off_diag & clear_los & (~in_range)] = STATUS_OUT_OF_RANGE
    status[off_diag & clear_los & in_range & (~in_fov)] = STATUS_OUTSIDE_FOV
    status[visible] = STATUS_VISIBLE

    M = visible.astype(np.uint8)
    return M, status
