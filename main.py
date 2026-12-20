"""CLI entry point for the Lunar Satellite Constellation Visibility Simulator."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np

from config import ELFO_PRESET, VALID_POINTING_MODES, SimulationConfig
from constellation import (
    export_constellation_template,
    generate_constellation,
    generate_preset_constellation,
    load_constellation_from_file,
)
from gimbal import compute_boresights, resolve_satellite_gimbal_angles
from orbits import OrbitalElements, propagate_keplerian
from visibility import compute_visibility_batch


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    defaults = SimulationConfig()
    parser = argparse.ArgumentParser(
        description="Simulate a lunar satellite constellation in ELFOs, gimbal pointing, and directed visibility."
    )
    parser.add_argument(
        "--mode",
        choices=["view", "export"],
        default="view",
        help="Execution mode: 'view' launches interactive 3D GUI, 'export' writes batch outputs headlessly.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to an Excel (.xlsx) or CSV (.csv) file defining satellite Keplerian elements.",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="Optional worksheet name when loading from Excel.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=defaults.preset_name,
        help="Constellation preset name (default: 'elfo').",
    )
    parser.add_argument(
        "--planes",
        type=int,
        default=None,
        help=f"Number of orbital planes for auto-generation (default: {ELFO_PRESET.default_num_planes}).",
    )
    parser.add_argument(
        "--sats-per-plane",
        type=int,
        default=None,
        help=f"Satellites per plane for auto-generation (default: {ELFO_PRESET.default_sats_per_plane}).",
    )
    parser.add_argument(
        "--phase-offset",
        type=float,
        default=None,
        help="Inter-plane mean-anomaly stagger [deg] (default: 180 / sats_per_plane).",
    )

    # Optional orbital element overrides for automatic generation
    parser.add_argument("--a", type=float, default=None, help="Semi-major axis [km].")
    parser.add_argument("--e", type=float, default=None, help="Eccentricity [0 <= e < 1].")
    parser.add_argument("--inc", type=float, default=None, help="Inclination [deg].")
    parser.add_argument("--argp", type=float, default=None, help="Argument of perilune [deg].")

    # Propagation timing
    parser.add_argument(
        "--steps",
        type=int,
        default=defaults.total_steps,
        help=f"Total simulation time steps (default: {defaults.total_steps}).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=defaults.dt_sec,
        help=f"Time step duration in seconds (default: {defaults.dt_sec}).",
    )

    # Visibility & gimbal settings
    parser.add_argument(
        "--r-max",
        type=float,
        default=defaults.r_max_km,
        help=f"Maximum communication range in km (default: {defaults.r_max_km}).",
    )
    parser.add_argument(
        "--h-atm",
        type=float,
        default=defaults.h_atm_km,
        help=f"Lunar atmosphere/terrain clearance buffer in km (default: {defaults.h_atm_km}).",
    )
    parser.add_argument(
        "--elevation-mask",
        type=float,
        default=defaults.elevation_mask_deg,
        help=f"Optional grazing elevation mask in degrees (default: {defaults.elevation_mask_deg}).",
    )
    parser.add_argument(
        "--pointing-mode",
        choices=list(VALID_POINTING_MODES),
        default=defaults.pointing_mode,
        help=f"Gimbal base pointing mode (default: {defaults.pointing_mode}).",
    )
    parser.add_argument(
        "--theta-max",
        type=float,
        default=defaults.theta_max_deg,
        help=f"Conical gimbal half-angle in degrees (default: {defaults.theta_max_deg}).",
    )
    parser.add_argument(
        "--pitch",
        type=float,
        default=None,
        help="Global gimbal pitch override in degrees [-90, 90].",
    )
    parser.add_argument(
        "--roll",
        type=float,
        default=None,
        help="Global gimbal roll override in degrees [-45, 45].",
    )
    parser.add_argument(
        "--focus-sat",
        type=int,
        default=defaults.focus_sat,
        help=f"Initial focus satellite index for 3D viewer (default: {defaults.focus_sat}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for export mode (default: 'outputs').",
    )
    parser.add_argument(
        "--export-template",
        type=str,
        default=None,
        help="Optional path to write an example Excel constellation template and exit.",
    )
    return parser


def load_or_build_satellites(args: argparse.Namespace, cfg: SimulationConfig) -> list[OrbitalElements]:
    """Load satellites from Excel/CSV or build from preset / CLI constellation arguments."""
    if args.input is not None:
        return load_constellation_from_file(
            args.input,
            sheet_name=args.sheet,
            moon_radius_km=cfg.moon_radius_km,
        )

    if args.preset is not None:
        return generate_preset_constellation(
            preset_name=args.preset,
            num_planes=args.planes,
            sats_per_plane=args.sats_per_plane,
            inter_plane_phase_offset_deg=args.phase_offset,
            semi_major_axis_km=args.a,
            eccentricity=args.e,
            inclination_deg=args.inc,
            argument_of_perilune_deg=args.argp,
            default_pitch_deg=cfg.default_pitch_deg,
            default_roll_deg=cfg.default_roll_deg,
            moon_radius_km=cfg.moon_radius_km,
        )

    return generate_constellation(
        num_planes=args.planes or cfg.num_planes,
        sats_per_plane=args.sats_per_plane or cfg.sats_per_plane,
        semi_major_axis_km=args.a or cfg.semi_major_axis_km,
        eccentricity=cfg.eccentricity if args.e is None else args.e,
        inclination_deg=cfg.inclination_deg if args.inc is None else args.inc,
        argument_of_perilune_deg=cfg.argument_of_perilune_deg if args.argp is None else args.argp,
        inter_plane_phase_offset_deg=args.phase_offset,
        default_pitch_deg=cfg.default_pitch_deg,
        default_roll_deg=cfg.default_roll_deg,
        moon_radius_km=cfg.moon_radius_km,
    )


def export_matrix_batch_csv(
    matrix_batch: np.ndarray,
    times_sec: np.ndarray,
    output_path: Path,
) -> None:
    """Write a (T, N, N) matrix batch to a human-readable CSV across all time steps."""
    t_steps, n_sats, _ = matrix_batch.shape
    header = ["step", "time_sec", "source_sat", *[f"sat_{j}" for j in range(n_sats)]]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for t_idx in range(t_steps):
            t_val = float(times_sec[t_idx])
            mat = matrix_batch[t_idx]
            for i in range(n_sats):
                writer.writerow([t_idx, f"{t_val:g}", i, *mat[i].tolist()])


def run_simulation(args: argparse.Namespace) -> None:
    """Execute propagation, gimbal boresight calculation, visibility checks, and mode action."""
    if args.export_template:
        out_path = export_constellation_template(args.export_template)
        print(f"Wrote example constellation template to: {out_path}")
        return

    cfg = SimulationConfig(
        r_max_km=args.r_max,
        h_atm_km=args.h_atm,
        elevation_mask_deg=args.elevation_mask,
        pointing_mode=args.pointing_mode,
        theta_max_deg=args.theta_max,
        dt_sec=args.dt,
        total_steps=args.steps,
        focus_sat=args.focus_sat,
    )

    satellites = load_or_build_satellites(args, cfg)
    n_sats = len(satellites)
    if not (0 <= cfg.focus_sat < n_sats):
        raise ValueError(f"--focus-sat must be in [0, {n_sats - 1}], got {cfg.focus_sat}")

    positions_km, velocities_km_s = propagate_keplerian(
        satellites=satellites,
        dt_sec=cfg.dt_sec,
        total_steps=cfg.total_steps,
        mu_moon_km3_s2=cfg.mu_moon_km3_s2,
    )

    pitch_deg, roll_deg = resolve_satellite_gimbal_angles(
        satellites=satellites,
        pitch_deg=args.pitch,
        roll_deg=args.roll,
        default_pitch_deg=cfg.default_pitch_deg,
        default_roll_deg=cfg.default_roll_deg,
    )

    boresights = compute_boresights(
        positions_km=positions_km,
        velocities_km_s=velocities_km_s,
        pointing_mode=cfg.pointing_mode,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
    )

    effective_clearance = cfg.effective_clearance_radius_km() - cfg.moon_radius_km
    M_batch, status_batch = compute_visibility_batch(
        positions_km=positions_km,
        boresights=boresights,
        r_max_km=cfg.r_max_km,
        theta_max_deg=cfg.theta_max_deg,
        moon_radius_km=cfg.moon_radius_km,
        h_atm_km=effective_clearance,
    )

    times_sec = np.arange(cfg.total_steps, dtype=np.float64) * cfg.dt_sec

    if args.mode == "export":
        import matplotlib

        matplotlib.use("Agg")
        from visualize import save_visibility_timeline

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        vis_path = out_dir / "visibility_matrices.npy"
        stat_path = out_dir / "status_matrices.npy"
        csv_path = out_dir / "matrix_t000.csv"
        vis_csv_path = out_dir / "visibility_matrices_full.csv"
        stat_csv_path = out_dir / "status_matrices_full.csv"
        timeline_path = out_dir / "visibility_timeline.png"

        np.save(vis_path, M_batch)
        np.save(stat_path, status_batch)
        np.savetxt(csv_path, M_batch[0], fmt="%d", delimiter=",")
        export_matrix_batch_csv(M_batch, times_sec, vis_csv_path)
        export_matrix_batch_csv(status_batch, times_sec, stat_csv_path)
        save_visibility_timeline(status_batch, times_sec, timeline_path)

        print(f"Exported visibility batch {M_batch.shape} ({M_batch.dtype}) -> {vis_path}")
        print(f"Exported status batch     {status_batch.shape} ({status_batch.dtype}) -> {stat_path}")
        print(f"Exported t=0 matrix CSV   {M_batch[0].shape} -> {csv_path}")
        print(f"Exported full vis CSV     ({M_batch.shape[0] * M_batch.shape[1]} rows) -> {vis_csv_path}")
        print(f"Exported full status CSV  ({status_batch.shape[0] * status_batch.shape[1]} rows) -> {stat_csv_path}")
        print(f"Exported timeline plot    -> {timeline_path}")
    else:
        from visualize import launch_visualization

        launch_visualization(
            positions_km=positions_km,
            boresights=boresights,
            M_batch=M_batch,
            status_batch=status_batch,
            times_sec=times_sec,
            theta_max_deg=cfg.theta_max_deg,
            r_max_km=cfg.r_max_km,
            moon_radius_km=cfg.moon_radius_km,
            focus_sat=cfg.focus_sat,
            satellites=satellites,
            mu_moon_km3_s2=cfg.mu_moon_km3_s2,
            velocities_km_s=velocities_km_s,
            pointing_mode=cfg.pointing_mode,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            h_atm_km=effective_clearance,
            dt_sec=cfg.dt_sec,
            num_planes=args.planes,
            sats_per_plane=args.sats_per_plane,
            argument_of_perilune_deg=args.argp,
            inter_plane_phase_offset_deg=args.phase_offset,
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_simulation(args)


if __name__ == "__main__":
    main()
