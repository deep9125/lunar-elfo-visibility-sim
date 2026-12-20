"""Interactive 3D Moon constellation & N x N visibility matrix visualization with live config UI."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons, Slider
import numpy as np

from config import (
    ELFO_PRESET,
    MU_MOON,
    PITCH_MAX_DEG,
    PITCH_MIN_DEG,
    R_M,
    ROLL_MAX_DEG,
    ROLL_MIN_DEG,
    VALID_POINTING_MODES,
    PointingMode,
)
from constellation import generate_constellation, generate_preset_constellation
from gimbal import compute_boresights
from orbits import KeplerianPropagator, OrbitalElements, propagate_keplerian
from visibility import (
    STATUS_BLOCKED_BY_MOON,
    STATUS_OUT_OF_RANGE,
    STATUS_OUTSIDE_FOV,
    STATUS_VISIBLE,
    compute_visibility_batch,
)


def _compute_full_orbit_tracks(
    satellites: Sequence[OrbitalElements] | None,
    positions_km: np.ndarray,
    mu_moon_km3_s2: float = MU_MOON,
    num_samples: int = 160,
) -> list[np.ndarray]:
    """Compute closed 3D orbital curves for display in the 3D panel."""
    n_sats = positions_km.shape[1]
    if satellites is None or len(satellites) != n_sats:
        return [positions_km[:, i, :] for i in range(n_sats)]

    tracks: list[np.ndarray] = []
    propagator = KeplerianPropagator(mu_moon_km3_s2=mu_moon_km3_s2)
    for sat in satellites:
        period_sec = 2.0 * np.pi * np.sqrt((sat.semi_major_axis_km ** 3) / mu_moon_km3_s2)
        t_orb = np.linspace(0.0, period_sec, num_samples, endpoint=True)
        eph = propagator.propagate([sat], t_orb)
        tracks.append(eph.positions_km[:, 0, :])
    return tracks


def _build_gimbal_cone_mesh(
    apex: np.ndarray,
    boresight: np.ndarray,
    theta_max_deg: float,
    cone_length_km: float,
    n_axial: int = 10,
    n_az: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 3D surface coordinates (X, Y, Z) for a conical gimbal FOV."""
    b = np.asarray(boresight, dtype=np.float64)
    b_norm = np.linalg.norm(b)
    if b_norm <= 1e-12:
        b = np.array([0.0, 0.0, 1.0])
    else:
        b = b / b_norm

    ref = np.array([0.0, 0.0, 1.0]) if abs(b[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(b, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(b, e1)
    e2 /= np.linalg.norm(e2)

    theta_rad = np.radians(float(theta_max_deg))
    s = np.linspace(0.0, cone_length_km, n_axial)
    phi = np.linspace(0.0, 2.0 * np.pi, n_az)
    S, PHI = np.meshgrid(s, phi, indexing="ij")

    axial = S * np.cos(theta_rad)
    radial = S * np.sin(theta_rad)

    pts = (
        apex[None, None, :]
        + axial[..., None] * b[None, None, :]
        + radial[..., None]
        * (np.cos(PHI)[..., None] * e1[None, None, :] + np.sin(PHI)[..., None] * e2[None, None, :])
    )
    return pts[..., 0], pts[..., 1], pts[..., 2]


def _set_slider_silent(slider: Slider, val: float) -> None:
    prev = slider.eventson
    slider.eventson = False
    slider.set_val(val)
    slider.eventson = prev


def launch_visualization(
    positions_km: np.ndarray,
    boresights: np.ndarray,
    M_batch: np.ndarray,
    status_batch: np.ndarray,
    times_sec: np.ndarray,
    theta_max_deg: float,
    r_max_km: float,
    moon_radius_km: float = R_M,
    focus_sat: int = 0,
    satellites: Sequence[OrbitalElements] | None = None,
    mu_moon_km3_s2: float = MU_MOON,
    interval_ms: int = 120,
    velocities_km_s: np.ndarray | None = None,
    pointing_mode: PointingMode = "along_track",
    pitch_deg: np.ndarray | None = None,
    roll_deg: np.ndarray | None = None,
    h_atm_km: float = 0.0,
    dt_sec: float = 60.0,
    num_planes: int | None = None,
    sats_per_plane: int | None = None,
    argument_of_perilune_deg: float | None = None,
    inter_plane_phase_offset_deg: float | None = None,
    initial_step: int = 0,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Launch the interactive 3D constellation & live N x N visibility matrix viewer with UI config controls."""
    t_steps, init_n_sats, _ = positions_km.shape
    if not (0 <= focus_sat < init_n_sats):
        raise ValueError(f"focus_sat must be in [0, {init_n_sats - 1}], got {focus_sat}")
    if not (0 <= initial_step < t_steps):
        raise ValueError(f"initial_step must be in [0, {t_steps - 1}], got {initial_step}")

    init_a = satellites[0].semi_major_axis_km if satellites else ELFO_PRESET.semi_major_axis_km
    init_e = satellites[0].eccentricity if satellites else ELFO_PRESET.eccentricity
    init_inc = satellites[0].inclination_deg if satellites else ELFO_PRESET.inclination_deg
    init_argp = (
        satellites[0].argument_of_perilune_deg
        if satellites and argument_of_perilune_deg is None
        else (ELFO_PRESET.argument_of_perilune_deg if argument_of_perilune_deg is None else argument_of_perilune_deg)
    )
    init_planes = num_planes if num_planes is not None else ELFO_PRESET.default_num_planes
    init_spp = (
        sats_per_plane
        if sats_per_plane is not None
        else max(1, init_n_sats // max(init_planes, 1))
    )

    init_pitch = (
        np.array(
            [0.0 if (satellites is None or satellites[i].pitch_deg is None) else float(satellites[i].pitch_deg) for i in range(init_n_sats)],
            dtype=np.float64,
        )
        if pitch_deg is None
        else np.asarray(pitch_deg, dtype=np.float64).copy()
    )
    init_roll = (
        np.array(
            [0.0 if (satellites is None or satellites[i].roll_deg is None) else float(satellites[i].roll_deg) for i in range(init_n_sats)],
            dtype=np.float64,
        )
        if roll_deg is None
        else np.asarray(roll_deg, dtype=np.float64).copy()
    )

    state = {
        "t": int(initial_step),
        "focus": int(focus_sat),
        "playing": True,
        "satellites": list(satellites) if satellites is not None else None,
        "pos": np.asarray(positions_km, dtype=np.float64),
        "vel": None if velocities_km_s is None else np.asarray(velocities_km_s, dtype=np.float64),
        "boresights": np.asarray(boresights, dtype=np.float64),
        "M": np.asarray(M_batch, dtype=np.uint8),
        "status": np.asarray(status_batch, dtype=np.uint8),
        "times": np.asarray(times_sec, dtype=np.float64),
        "pointing_mode": pointing_mode,
        "pitch_arr": init_pitch,
        "roll_arr": init_roll,
        "theta_max": float(theta_max_deg),
        "r_max": float(r_max_km),
        "h_atm": float(h_atm_km),
        "planes": int(init_planes),
        "spp": int(init_spp),
        "a": float(init_a),
        "e": float(init_e),
        "inc": float(init_inc),
        "argp": float(init_argp),
        "phase_offset": inter_plane_phase_offset_deg,
        "message": "",
    }

    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(
        "Lunar ELFO Constellation — Interactive 3D Gimbal Visibility & Configuration",
        fontsize=13,
        fontweight="bold",
    )

    # Main panels: 3D view (left), N x N heatmap (center), Config sidebar (right)
    ax3d = fig.add_axes([0.01, 0.16, 0.40, 0.76], projection="3d")
    ax_mat = fig.add_axes([0.495, 0.23, 0.245, 0.65])
    ax_focus = fig.add_axes([0.78, 0.76, 0.08, 0.15])
    ax_mode = fig.add_axes([0.875, 0.76, 0.105, 0.15])

    # Precompute static Moon sphere coordinates
    u_sph = np.linspace(0.0, 2.0 * np.pi, 32)
    v_sph = np.linspace(0.0, np.pi, 20)
    moon_x = moon_radius_km * np.outer(np.cos(u_sph), np.sin(v_sph))
    moon_y = moon_radius_km * np.outer(np.sin(u_sph), np.sin(v_sph))
    moon_z = moon_radius_km * np.outer(np.ones_like(u_sph), np.cos(v_sph))
    binary_cmap = ListedColormap(["#f0f2f5", "#2ca02c"])

    # Mutable scene artist holders rebuilt when constellation N or orbits change
    scene: dict = {
        "max_extent": 10000.0,
        "cone_len": 4000.0,
        "sat_scatter": None,
        "focus_scatter": None,
        "sat_labels": [],
        "link_lines": [],
        "cone_surf": None,
        "heatmap": None,
        "focus_rect": None,
        "cell_texts": [],
        "focus_widget": None,
    }

    # --- Sidebar headers & status text ---
    fig.text(0.78, 0.935, "Gimbal & Link Controls", fontsize=10, fontweight="bold")
    fig.text(0.78, 0.445, "Orbit / Constellation Config", fontsize=10, fontweight="bold")
    status_text = fig.text(0.03, 0.015, "", fontsize=9, color="#222222")

    # --- Playback controls ---
    ax_btn_play = fig.add_axes([0.03, 0.06, 0.09, 0.05])
    btn_play = Button(ax_btn_play, "Pause")

    ax_slider_t = fig.add_axes([0.16, 0.07, 0.56, 0.032])
    slider_t = Slider(
        ax=ax_slider_t,
        label="Step",
        valmin=0,
        valmax=max(t_steps - 1, 1),
        valinit=int(initial_step),
        valstep=1,
    )

    # --- Right sidebar: Gimbal & Visibility sliders ---
    ax_pitch = fig.add_axes([0.835, 0.70, 0.11, 0.025])
    slider_pitch = Slider(ax_pitch, "Pitch [°]", PITCH_MIN_DEG, PITCH_MAX_DEG, valinit=float(state["pitch_arr"][state["focus"]]), valstep=1.0)

    ax_roll = fig.add_axes([0.835, 0.66, 0.11, 0.025])
    slider_roll = Slider(ax_roll, "Roll [°]", ROLL_MIN_DEG, ROLL_MAX_DEG, valinit=float(state["roll_arr"][state["focus"]]), valstep=1.0)

    ax_apply_angles = fig.add_axes([0.78, 0.612, 0.20, 0.033])
    btn_apply_angles = Button(ax_apply_angles, "Apply Pitch/Roll to All Sats")

    ax_theta = fig.add_axes([0.835, 0.56, 0.11, 0.025])
    slider_theta = Slider(ax_theta, "FOV θ [°]", 5.0, 120.0, valinit=np.clip(state["theta_max"], 5.0, 120.0), valstep=1.0)

    ax_rmax = fig.add_axes([0.835, 0.52, 0.11, 0.025])
    slider_rmax = Slider(ax_rmax, "R_max", 2000.0, 40000.0, valinit=np.clip(state["r_max"], 2000.0, 40000.0), valstep=250.0)

    ax_hatm = fig.add_axes([0.835, 0.48, 0.11, 0.025])
    slider_hatm = Slider(ax_hatm, "h_atm", 0.0, 500.0, valinit=np.clip(state["h_atm"], 0.0, 500.0), valstep=5.0)

    # --- Right sidebar: Constellation / Orbit sliders ---
    ax_planes = fig.add_axes([0.835, 0.39, 0.11, 0.025])
    slider_planes = Slider(ax_planes, "Planes", 1, 6, valinit=np.clip(state["planes"], 1, 6), valstep=1)

    ax_spp = fig.add_axes([0.835, 0.35, 0.11, 0.025])
    slider_spp = Slider(ax_spp, "Sats/Pl", 1, 8, valinit=np.clip(state["spp"], 1, 8), valstep=1)

    ax_a = fig.add_axes([0.835, 0.31, 0.11, 0.025])
    slider_a = Slider(ax_a, "a [km]", 3000.0, 16000.0, valinit=np.clip(state["a"], 3000.0, 16000.0), valstep=50.0)

    ax_e = fig.add_axes([0.835, 0.27, 0.11, 0.025])
    slider_e = Slider(ax_e, "Ecc e", 0.0, 0.85, valinit=np.clip(state["e"], 0.0, 0.85), valstep=0.01)

    ax_inc = fig.add_axes([0.835, 0.23, 0.11, 0.025])
    slider_inc = Slider(ax_inc, "Inc [°]", 0.0, 180.0, valinit=np.clip(state["inc"], 0.0, 180.0), valstep=1.0)

    ax_apply_orbit = fig.add_axes([0.78, 0.17, 0.095, 0.038])
    btn_apply_orbit = Button(ax_apply_orbit, "Apply Orbit")

    ax_reset_elfo = fig.add_axes([0.885, 0.17, 0.095, 0.038])
    btn_reset_elfo = Button(ax_reset_elfo, "ELFO Preset")

    # Pointing mode selector
    ax_mode.set_title("Pointing Mode", fontsize=9)
    mode_radio = RadioButtons(
        ax_mode,
        list(VALID_POINTING_MODES),
        active=VALID_POINTING_MODES.index(state["pointing_mode"]),
    )

    def _update_status_banner(is_error: bool = False) -> None:
        if state["message"]:
            status_text.set_text(state["message"])
            status_text.set_color("#b00020" if is_error else "#1b5e20")
            return
        f = state["focus"]
        status_text.set_text(
            f"Mode: {state['pointing_mode']} | Focus {f}: pitch={state['pitch_arr'][f]:.0f}°, roll={state['roll_arr'][f]:.0f}° | "
            f"θ_max={state['theta_max']:.0f}°, R_max={state['r_max']:.0f} km, h_atm={state['h_atm']:.0f} km | "
            f"Orbit: a={state['a']:.1f} km, e={state['e']:.2f}, i={state['inc']:.1f}°"
        )
        status_text.set_color("#222222")

    def _recompute_boresights_and_visibility() -> None:
        if state["vel"] is not None:
            state["boresights"] = compute_boresights(
                positions_km=state["pos"],
                velocities_km_s=state["vel"],
                pointing_mode=state["pointing_mode"],
                pitch_deg=state["pitch_arr"],
                roll_deg=state["roll_arr"],
            )
        M_new, st_new = compute_visibility_batch(
            positions_km=state["pos"],
            boresights=state["boresights"],
            r_max_km=state["r_max"],
            theta_max_deg=state["theta_max"],
            moon_radius_km=moon_radius_km,
            h_atm_km=state["h_atm"],
        )
        state["M"] = M_new
        state["status"] = st_new
        state["message"] = ""

    def _sync_focus_angle_sliders() -> None:
        f = state["focus"]
        _set_slider_silent(slider_pitch, float(state["pitch_arr"][f]))
        _set_slider_silent(slider_roll, float(state["roll_arr"][f]))

    def _draw_frame() -> None:
        t = state["t"]
        f = state["focus"]
        n_sats = state["pos"].shape[1]
        pos = state["pos"][t]
        b = state["boresights"][t]

        scene["sat_scatter"]._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        scene["focus_scatter"]._offsets3d = ([pos[f, 0]], [pos[f, 1]], [pos[f, 2]])

        label_offset = scene["max_extent"] * 0.025
        for idx in range(n_sats):
            lbl = scene["sat_labels"][idx]
            lbl.set_position((pos[idx, 0] + label_offset, pos[idx, 1] + label_offset))
            lbl.set_3d_properties(pos[idx, 2] + label_offset, zdir=None)
            lbl.set_fontweight("bold" if idx == f else "normal")
            lbl.set_color("#d95f02" if idx == f else "#111111")

        if scene["cone_surf"] is not None:
            scene["cone_surf"].remove()
        cx, cy, cz = _build_gimbal_cone_mesh(
            apex=pos[f],
            boresight=b[f],
            theta_max_deg=state["theta_max"],
            cone_length_km=scene["cone_len"],
        )
        scene["cone_surf"] = ax3d.plot_surface(
            cx, cy, cz, color="#17becf", alpha=0.20, edgecolor="none", shade=False
        )

        st_row = state["status"][t, f]
        for j in range(n_sats):
            line = scene["link_lines"][j]
            if j == f:
                line.set_data([], [])
                line.set_3d_properties([])
                continue
            line.set_data([pos[f, 0], pos[j, 0]], [pos[f, 1], pos[j, 1]])
            line.set_3d_properties([pos[f, 2], pos[j, 2]])

            code = int(st_row[j])
            if code == STATUS_VISIBLE:
                line.set_color("#2ca02c")
                line.set_linestyle("-")
                line.set_linewidth(1.9)
                line.set_alpha(0.95)
            elif code == STATUS_BLOCKED_BY_MOON:
                line.set_color("#d62728")
                line.set_linestyle("--")
                line.set_linewidth(1.5)
                line.set_alpha(0.85)
            elif code in (STATUS_OUT_OF_RANGE, STATUS_OUTSIDE_FOV):
                line.set_color("#7f7f7f")
                line.set_linestyle(":")
                line.set_linewidth(1.2)
                line.set_alpha(0.70)

        M_t = state["M"][t]
        scene["heatmap"].set_data(M_t)
        scene["focus_rect"].set_y(f - 0.5)
        if scene["cell_texts"]:
            for i in range(n_sats):
                for j in range(n_sats):
                    val = int(M_t[i, j])
                    scene["cell_texts"][i][j].set_text(str(val))
                    scene["cell_texts"][i][j].set_color("#ffffff" if val == 1 else "#1b1f23")

        vis_count = int(np.sum(M_t[f]))
        ax3d.set_title(
            f"3D Constellation (t={state['times'][t]:.0f}s, step={t}/{t_steps - 1}, focus={f})",
            fontsize=10.5,
        )
        ax_mat.set_title(
            f"Directed Visibility M(t) | Focus {f} links: {vis_count}/{n_sats - 1}",
            fontsize=10.5,
        )
        _update_status_banner(is_error=False)
        fig.canvas.draw_idle()

    def _rebuild_scene_artists() -> None:
        """Rebuild 3D static/dynamic artists, heatmap grid, and focus selector for current N."""
        n_sats = state["pos"].shape[1]
        if state["focus"] >= n_sats:
            state["focus"] = 0

        # Preserve camera elevation/azimuth if already initialized
        elev = getattr(ax3d, "elev", 30.0)
        azim = getattr(ax3d, "azim", -60.0)

        ax3d.clear()
        ax3d.view_init(elev=elev, azim=azim)
        ax3d.plot_surface(
            moon_x,
            moon_y,
            moon_z,
            color="#9da3aa",
            alpha=0.92,
            linewidth=0.2,
            edgecolor="#6c727a",
            shade=True,
        )

        orbit_tracks = _compute_full_orbit_tracks(
            state["satellites"], state["pos"], mu_moon_km3_s2=mu_moon_km3_s2
        )
        for idx, track in enumerate(orbit_tracks):
            ax3d.plot(
                track[:, 0],
                track[:, 1],
                track[:, 2],
                color="#5b7aa8",
                alpha=0.30,
                linewidth=0.9,
                linestyle="-",
                label="Orbital paths" if idx == 0 else None,
            )

        max_extent = max(float(np.max(np.abs(state["pos"]))) * 1.12, moon_radius_km * 2.0)
        scene["max_extent"] = max_extent
        scene["cone_len"] = min(state["r_max"] * 0.38, max_extent * 0.55)
        ax3d.set_xlim(-max_extent, max_extent)
        ax3d.set_ylim(-max_extent, max_extent)
        ax3d.set_zlim(-max_extent, max_extent)
        ax3d.set_box_aspect([1, 1, 1])
        ax3d.set_xlabel("X [km]")
        ax3d.set_ylabel("Y [km]")
        ax3d.set_zlabel("Z [km]")

        scene["sat_scatter"] = ax3d.scatter([], [], [], s=50, c="#1f77b4", depthshade=False, zorder=5, label="Satellites")
        scene["focus_scatter"] = ax3d.scatter([], [], [], s=140, c="#ff7f0e", marker="*", depthshade=False, zorder=6, label="Focus satellite")
        scene["sat_labels"] = [
            ax3d.text(0.0, 0.0, 0.0, f"{i}", fontsize=8, color="#111111", zorder=7)
            for i in range(n_sats)
        ]
        scene["link_lines"] = [ax3d.plot([], [], [], linewidth=1.5)[0] for _ in range(n_sats)]
        scene["cone_surf"] = None

        ax3d.plot([], [], [], color="#2ca02c", linestyle="-", linewidth=1.8, label="Visible")
        ax3d.plot([], [], [], color="#d62728", linestyle="--", linewidth=1.5, label="Blocked by Moon")
        ax3d.plot([], [], [], color="#7f7f7f", linestyle=":", linewidth=1.3, label="Out of range / FOV")
        ax3d.legend(loc="upper left", fontsize=8, framealpha=0.88)

        # Rebuild heatmap
        ax_mat.clear()
        scene["heatmap"] = ax_mat.imshow(
            state["M"][state["t"]],
            cmap=binary_cmap,
            vmin=0,
            vmax=1,
            aspect="equal",
            origin="upper",
            interpolation="nearest",
        )
        sats = state["satellites"]
        sat_tick_labels = [
            f"{i}" if (sats is None or not sats[i].name) else f"{i}:{sats[i].name}"
            for i in range(n_sats)
        ]
        ax_mat.set_xticks(np.arange(n_sats))
        ax_mat.set_yticks(np.arange(n_sats))
        ax_mat.set_xticklabels(sat_tick_labels, rotation=45, ha="right", fontsize=8)
        ax_mat.set_yticklabels(sat_tick_labels, fontsize=8)
        ax_mat.set_xticks(np.arange(-0.5, n_sats, 1), minor=True)
        ax_mat.set_yticks(np.arange(-0.5, n_sats, 1), minor=True)
        ax_mat.grid(which="minor", color="#9aa0a6", linestyle="-", linewidth=0.9)
        ax_mat.tick_params(which="minor", bottom=False, left=False)
        ax_mat.set_xlabel("Target Satellite j")
        ax_mat.set_ylabel("Source Satellite i")

        scene["focus_rect"] = Rectangle(
            (-0.5, state["focus"] - 0.5),
            n_sats,
            1.0,
            fill=False,
            edgecolor="#ff7f0e",
            linewidth=2.6,
            zorder=4,
        )
        ax_mat.add_patch(scene["focus_rect"])

        scene["cell_texts"] = []
        if n_sats <= 14:
            for i in range(n_sats):
                row_txt = []
                for j in range(n_sats):
                    txt = ax_mat.text(
                        j,
                        i,
                        str(int(state["M"][state["t"], i, j])),
                        ha="center",
                        va="center",
                        fontsize=8 if n_sats <= 10 else 6.5,
                        color="#1b1f23",
                        fontweight="bold",
                    )
                    row_txt.append(txt)
                scene["cell_texts"].append(row_txt)

        # Rebuild focus selector widget (disconnect old widget first to avoid stale draw_event hooks)
        if scene["focus_widget"] is not None:
            scene["focus_widget"].disconnect_events()
            scene["focus_widget"] = None
        ax_focus.clear()
        if n_sats <= 8:
            ax_focus.set_position([0.78, 0.76, 0.08, 0.15])
            ax_focus.set_title("Focus Sat", fontsize=9)
            radio = RadioButtons(ax_focus, [str(i) for i in range(n_sats)], active=state["focus"])

            def _on_focus_radio(label: str) -> None:
                state["focus"] = int(label)
                _sync_focus_angle_sliders()
                _draw_frame()

            radio.on_clicked(_on_focus_radio)
            scene["focus_widget"] = radio
        else:
            ax_focus.set_position([0.78, 0.82, 0.08, 0.03])
            ax_focus.set_title("Focus Sat", fontsize=9)
            f_slider = Slider(
                ax=ax_focus,
                label="",
                valmin=0,
                valmax=max(n_sats - 1, 1),
                valinit=state["focus"],
                valstep=1,
            )

            def _on_focus_slider(val: float) -> None:
                state["focus"] = int(val)
                _sync_focus_angle_sliders()
                _draw_frame()

            f_slider.on_changed(_on_focus_slider)
            scene["focus_widget"] = f_slider

        _sync_focus_angle_sliders()
        _draw_frame()

    # --- Callbacks for live gimbal / visibility config ---
    def _on_mode_change(label: str) -> None:
        state["pointing_mode"] = label  # type: ignore[assignment]
        _recompute_boresights_and_visibility()
        _draw_frame()

    def _on_pitch_change(val: float) -> None:
        state["pitch_arr"][state["focus"]] = float(val)
        _recompute_boresights_and_visibility()
        _draw_frame()

    def _on_roll_change(val: float) -> None:
        state["roll_arr"][state["focus"]] = float(val)
        _recompute_boresights_and_visibility()
        _draw_frame()

    def _on_apply_angles_all(_event) -> None:
        f = state["focus"]
        state["pitch_arr"][:] = state["pitch_arr"][f]
        state["roll_arr"][:] = state["roll_arr"][f]
        _recompute_boresights_and_visibility()
        _draw_frame()

    def _on_theta_change(val: float) -> None:
        state["theta_max"] = float(val)
        _recompute_boresights_and_visibility()
        _draw_frame()

    def _on_rmax_change(val: float) -> None:
        state["r_max"] = float(val)
        scene["cone_len"] = min(state["r_max"] * 0.38, scene["max_extent"] * 0.55)
        _recompute_boresights_and_visibility()
        _draw_frame()

    def _on_hatm_change(val: float) -> None:
        state["h_atm"] = float(val)
        _recompute_boresights_and_visibility()
        _draw_frame()

    # --- Callbacks for constellation / orbit rebuild ---
    def _apply_orbit_params(use_elfo_preset: bool = False) -> None:
        if use_elfo_preset:
            planes = ELFO_PRESET.default_num_planes
            spp = ELFO_PRESET.default_sats_per_plane
            a = ELFO_PRESET.semi_major_axis_km
            e = ELFO_PRESET.eccentricity
            inc = ELFO_PRESET.inclination_deg
            argp = ELFO_PRESET.argument_of_perilune_deg
            _set_slider_silent(slider_planes, planes)
            _set_slider_silent(slider_spp, spp)
            _set_slider_silent(slider_a, a)
            _set_slider_silent(slider_e, e)
            _set_slider_silent(slider_inc, inc)
        else:
            planes = int(slider_planes.val)
            spp = int(slider_spp.val)
            a = float(slider_a.val)
            e = float(slider_e.val)
            inc = float(slider_inc.val)
            argp = state["argp"]

        try:
            if use_elfo_preset:
                new_sats = generate_preset_constellation(
                    preset_name="elfo",
                    num_planes=planes,
                    sats_per_plane=spp,
                    inter_plane_phase_offset_deg=state["phase_offset"],
                    moon_radius_km=moon_radius_km,
                )
            else:
                raans = (
                    ELFO_PRESET.raan_values_deg
                    if ELFO_PRESET.raan_values_deg is not None and planes == len(ELFO_PRESET.raan_values_deg)
                    else None
                )
                new_sats = generate_constellation(
                    num_planes=planes,
                    sats_per_plane=spp,
                    semi_major_axis_km=a,
                    eccentricity=e,
                    inclination_deg=inc,
                    argument_of_perilune_deg=argp,
                    raan_values_deg=raans,
                    inter_plane_phase_offset_deg=state["phase_offset"],
                    moon_radius_km=moon_radius_km,
                )
            new_pos, new_vel = propagate_keplerian(
                satellites=new_sats,
                dt_sec=dt_sec,
                total_steps=t_steps,
                mu_moon_km3_s2=mu_moon_km3_s2,
            )
        except ValueError as exc:
            state["message"] = f"Invalid orbit config: {exc}"
            _update_status_banner(is_error=True)
            fig.canvas.draw_idle()
            return

        new_n = len(new_sats)
        cur_f = min(state["focus"], new_n - 1)
        f_pitch = float(slider_pitch.val)
        f_roll = float(slider_roll.val)

        state["satellites"] = new_sats
        state["pos"] = new_pos
        state["vel"] = new_vel
        state["planes"] = planes
        state["spp"] = spp
        state["a"] = a
        state["e"] = e
        state["inc"] = inc
        state["argp"] = argp
        state["focus"] = cur_f
        state["pitch_arr"] = np.full(new_n, f_pitch, dtype=np.float64)
        state["roll_arr"] = np.full(new_n, f_roll, dtype=np.float64)

        _recompute_boresights_and_visibility()
        _rebuild_scene_artists()

    mode_radio.on_clicked(_on_mode_change)
    slider_pitch.on_changed(_on_pitch_change)
    slider_roll.on_changed(_on_roll_change)
    btn_apply_angles.on_clicked(_on_apply_angles_all)
    slider_theta.on_changed(_on_theta_change)
    slider_rmax.on_changed(_on_rmax_change)
    slider_hatm.on_changed(_on_hatm_change)
    btn_apply_orbit.on_clicked(lambda _e: _apply_orbit_params(use_elfo_preset=False))
    btn_reset_elfo.on_clicked(lambda _e: _apply_orbit_params(use_elfo_preset=True))

    def _on_slider_t(val: float) -> None:
        state["t"] = int(val)
        _draw_frame()

    slider_t.on_changed(_on_slider_t)

    anim_holder = {"anim": None}

    def _toggle_play(_event) -> None:
        anim = anim_holder["anim"]
        if state["playing"]:
            state["playing"] = False
            btn_play.label.set_text("Play")
            if anim is not None:
                anim.pause()
        else:
            state["playing"] = True
            btn_play.label.set_text("Pause")
            if anim is not None:
                anim.resume()
        fig.canvas.draw_idle()

    btn_play.on_clicked(_toggle_play)

    def _animate(_frame: int) -> None:
        if not state["playing"] or t_steps <= 1:
            return
        state["t"] = (state["t"] + 1) % t_steps
        _set_slider_silent(slider_t, state["t"])
        _draw_frame()

    _rebuild_scene_artists()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180)

    if show and t_steps > 1:
        anim_holder["anim"] = FuncAnimation(
            fig,
            _animate,
            interval=interval_ms,
            blit=False,
            cache_frame_data=False,
        )
        fig._anim_ref = anim_holder["anim"]  # Keep strong reference for Matplotlib timer

    # Retain widget references on figure so callbacks stay active
    fig._ui_widgets = (
        btn_play,
        btn_apply_angles,
        btn_apply_orbit,
        btn_reset_elfo,
        mode_radio,
        slider_t,
        slider_pitch,
        slider_roll,
        slider_theta,
        slider_rmax,
        slider_hatm,
        slider_planes,
        slider_spp,
        slider_a,
        slider_e,
        slider_inc,
        scene,
    )

    if show:
        plt.show()
    else:
        plt.close(fig)


def save_visibility_timeline(
    status_batch: np.ndarray,
    times_sec: np.ndarray,
    output_path: str | Path,
    title: str | None = None,
) -> Path:
    """Plot and save directed link status counts over time to a PNG image."""
    st = np.asarray(status_batch, dtype=np.uint8)
    t = np.asarray(times_sec, dtype=np.float64)
    if st.ndim != 3 or st.shape[1] != st.shape[2]:
        raise ValueError(f"status_batch must have shape (T, N, N), got {st.shape}")
    if t.shape != (st.shape[0],):
        raise ValueError(f"times_sec must have shape ({st.shape[0]},), got {t.shape}")

    n_sats = st.shape[1]
    total_pairs = max(n_sats * (n_sats - 1), 1)
    max_t = float(t[-1]) if len(t) > 0 else 0.0
    if max_t >= 7200.0:
        x_vals, x_label = t / 3600.0, "Time [hours]"
    elif max_t >= 120.0:
        x_vals, x_label = t / 60.0, "Time [minutes]"
    else:
        x_vals, x_label = t, "Time [seconds]"

    marker = "o" if len(t) == 1 else None
    series = (
        (STATUS_VISIBLE, "Visible (1)", "#2ca02c", "-", 2.0),
        (STATUS_BLOCKED_BY_MOON, "Blocked by Moon (2)", "#d62728", "--", 1.8),
        (STATUS_OUT_OF_RANGE, "Out of Range (3)", "#ff7f0e", "-.", 1.6),
        (STATUS_OUTSIDE_FOV, "Outside FOV (4)", "#7f7f7f", ":", 1.6),
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for code, label, color, ls, lw in series:
        counts = np.sum(st == code, axis=(1, 2))
        ax.plot(x_vals, counts, label=label, color=color, linestyle=ls, linewidth=lw, marker=marker)

    ax.set_title(
        title or f"Directed Link Status Over Time ({n_sats} Satellites, {total_pairs} Ordered Pairs)"
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(f"Directed Pair Count (out of {total_pairs})")
    ax.set_ylim(-0.5, total_pairs + 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
