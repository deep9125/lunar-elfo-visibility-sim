"""Centralized configuration for the Moon-centered ELFO constellation simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

# Physical constants (Moon-centered inertial frame)
R_M: float = 1737.4  # Mean lunar radius [km]
MU_MOON: float = 4902.800066  # Lunar gravitational parameter [km^3 / s^2]

# Gimbal limits and pointing modes
PointingMode = Literal["along_track", "nadir", "cross_track"]
VALID_POINTING_MODES: tuple[PointingMode, ...] = ("along_track", "nadir", "cross_track")

PITCH_MIN_DEG: float = -90.0
PITCH_MAX_DEG: float = 90.0
ROLL_MIN_DEG: float = -45.0
ROLL_MAX_DEG: float = 45.0


@dataclass(frozen=True)
class OrbitalPreset:
    """Orbital template for automatic constellation generation."""

    name: str
    semi_major_axis_km: float
    eccentricity: float
    inclination_deg: float
    argument_of_perilune_deg: float
    raan_values_deg: tuple[float, ...] | None = None
    default_num_planes: int = 2
    default_sats_per_plane: int = 4
    inter_plane_phase_offset_deg: float | None = None  # None -> auto half-step stagger (180 / sats_per_plane)


# Baseline two-plane ESA Moonlight-style Elliptical Lunar Frozen Orbit (ELFO) preset
ELFO_PRESET = OrbitalPreset(
    name="elfo",
    semi_major_axis_km=9750.7,
    eccentricity=0.70,
    inclination_deg=63.2,
    argument_of_perilune_deg=90.0,
    raan_values_deg=(0.0, 180.0),
    default_num_planes=2,
    default_sats_per_plane=4,
    inter_plane_phase_offset_deg=None,
)

PRESETS: dict[str, OrbitalPreset] = {
    "elfo": ELFO_PRESET,
}


@dataclass
class SimulationConfig:
    """Top-level simulation configuration."""

    # Celestial & visibility parameters
    moon_radius_km: float = R_M
    mu_moon_km3_s2: float = MU_MOON
    r_max_km: float = 25000.0
    h_atm_km: float = 0.0  # Lunar atmosphere / terrain clearance buffer [km]
    elevation_mask_deg: float = 0.0  # Optional grazing elevation mask [deg]

    # Orbit / constellation defaults (ELFO preset by default)
    preset_name: str = "elfo"
    semi_major_axis_km: float = ELFO_PRESET.semi_major_axis_km
    eccentricity: float = ELFO_PRESET.eccentricity
    inclination_deg: float = ELFO_PRESET.inclination_deg
    argument_of_perilune_deg: float = ELFO_PRESET.argument_of_perilune_deg
    num_planes: int = ELFO_PRESET.default_num_planes
    sats_per_plane: int = ELFO_PRESET.default_sats_per_plane
    raan_values_deg: Sequence[float] | None = field(default_factory=lambda: list(ELFO_PRESET.raan_values_deg or ()))
    inter_plane_phase_offset_deg: float | None = ELFO_PRESET.inter_plane_phase_offset_deg

    # Gimbal configuration
    pointing_mode: PointingMode = "along_track"
    default_pitch_deg: float = 0.0
    default_roll_deg: float = 0.0
    theta_max_deg: float = 60.0
    pitch_min_deg: float = PITCH_MIN_DEG
    pitch_max_deg: float = PITCH_MAX_DEG
    roll_min_deg: float = ROLL_MIN_DEG
    roll_max_deg: float = ROLL_MAX_DEG

    # Time stepping & visualization
    dt_sec: float = 60.0
    total_steps: int = 120
    focus_sat: int = 0

    def effective_clearance_radius_km(self) -> float:
        """Return effective lunar occlusion radius including terrain/atmosphere buffer and optional elevation mask."""
        base_r = self.moon_radius_km + self.h_atm_km
        if self.elevation_mask_deg > 0.0:
            # Horizon grazing buffer if elevation mask is configured
            import math
            return base_r / max(math.cos(math.radians(self.elevation_mask_deg)), 1e-6)
        return base_r
