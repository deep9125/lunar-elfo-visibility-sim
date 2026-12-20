# Lunar Satellite Constellation Simulator (ELFO)

A modular Python project to simulate a constellation of satellites orbiting the Moon in **Elliptical Lunar Frozen Orbits (ELFOs)**, model each satellite's **steerable gimbal boresight**, check **lunar occlusion, range, and field-of-view (FOV)** constraints, compute **directed `N × N` visibility matrices `M(t)`**, and explore everything in an **interactive 3D + heatmap UI** or **headless batch exports**.

---

## 1. The Basics: What Problem Does This Simulate?

When satellites orbit the Moon to provide communications or navigation (such as ESA's Moonlight architecture), two satellites `i` and `j` can only talk to each other at time `t` if **all three conditions** hold:

1. **Clear Line of Sight (No Moon Occlusion):** The straight line segment between satellite `i` and satellite `j` does not pass through the Moon (plus an optional terrain/atmosphere clearance buffer `h_atm`).
2. **Within Communication Range:** The distance `d = ||p_j - p_i||` is less than or equal to `R_MAX`.
3. **Inside Satellite `i`'s Gimbal Cone:** Satellite `i`'s antenna/optical terminal points along unit boresight vector `b_i`, and target satellite `j` lies within half-angle `theta_max` of `b_i`.

Because satellite `i` might be pointing toward satellite `j` while satellite `j` is pointing somewhere else, visibility is **directed**: `M[i, j]` can be `1` while `M[j, i]` is `0`.

---

## 2. Core Concepts Explained

### A. Keplerian Orbital Elements (How Orbits Are Defined)
Every satellite's orbit around the Moon (centered at `(0, 0, 0)`, radius `R_M = 1737.4 km`, gravitational parameter `μ = 4902.800066 km³/s²`) is defined by six classical numbers:

| Element | Symbol | Meaning |
| --- | --- | --- |
| `semi_major_axis_km` | `a` | Half of the ellipse's longest diameter (controls orbit size & period) |
| `eccentricity` | `e` | Orbit shape (`0` = circle, `0 < e < 1` = ellipse) |
| `inclination_deg` | `i` | Tilt of the orbital plane relative to the lunar equator (`0°–180°`) |
| `raan_deg` | `Ω` | Right Ascension of Ascending Node — rotates the orbital plane around the Moon's Z-axis |
| `argument_of_perilune_deg` | `ω` | Rotates the ellipse inside its plane (where closest approach to the Moon occurs) |
| `mean_anomaly_deg` | `M₀` | Satellite's starting position along the orbit at `t = 0` |

### B. Default ELFO Preset (ESA Moonlight Baseline)
An **Elliptical Lunar Frozen Orbit (ELFO)** is a highly eccentric, inclined lunar orbit chosen so that long-term gravitational perturbations cancel out, minimizing station-keeping fuel while giving long dwell times over the lunar poles.

The built-in `--preset elfo` configuration uses:
- **Semi-major axis (`a`):** `9750.7 km`
- **Eccentricity (`e`):** `0.70` (perilune radius `a(1 - e) = 2925.21 km`, apolune radius `a(1 + e) = 16576.19 km`)
- **Inclination (`i`):** `63.2°`
- **Argument of perilune (`ω`):** `90°`
- **Default constellation:** `2` orbital planes (`RAAN = 0°` and `180°`) with `4` evenly spaced satellites per plane (`90°` apart), and Plane 2 staggered by half a step (`45°`, configurable via `--phase-offset`).

### C. Gimbal Pointing & Local Orbital Frame
Each satellite carries a gimbaled terminal whose zero-angle boresight `b₀` can be set to one of three modes:

- **`along_track`**: Points along the satellite's velocity vector (`v / ||v||`).
- **`nadir`**: Points straight toward the center of the Moon (`-r / ||r||`).
- **`cross_track`**: Points along the orbit normal (`(r × v) / ||r × v||`).

Let `r_hat = r / ||r||` and `h_hat = (r × v) / ||r × v||`. `gimbal.py` constructs a right-handed orthonormal triad `(u_roll, u_pitch, b₀)` (`u_roll × u_pitch = b₀`):

| Mode | `b₀` (zero-angle boresight) | `u_pitch` (pitch axis) | `u_roll` (roll axis) |
| --- | --- | --- | --- |
| `nadir` | `-r_hat` | `-h_hat` | `u_pitch × b₀` (along-track horizontal) |
| `along_track` | `v / ||v||` | `-h_hat` | `u_pitch × b₀` (in-plane co-normal) |
| `cross_track` | `h_hat` | `unit(h_hat × r_hat)` | `u_pitch × b₀` (radial outward) |

Per-satellite **pitch** (`[-90°, +90°]`) rotates around `u_pitch`, followed by **roll** (`[-45°, +45°]`) around `u_roll`:

```text
b_local = [ sin(pitch),  -sin(roll) * cos(pitch),  cos(roll) * cos(pitch) ]
b_world = b_local[0]*u_roll + b_local[1]*u_pitch + b_local[2]*b0
```

### D. Visibility Math & Diagnostic Status Codes
For every ordered pair `(i -> j)` with `i != j`, `visibility.py` sets `v = p_j - p_i` and `d = ||v||`:

1. **Moon occlusion** (checked on the finite segment from `p_i` to `p_j`):
   ```text
   u = clip(-(p_i · v) / (v · v), 0.0, 1.0)
   closest = p_i + u * v
   clear_los = ||closest|| > (R_M + h_atm)
   ```
2. **Range**: `d <= R_MAX`
3. **Gimbal cone**: `dot(b_i, v / d) >= cos(radians(theta_max))`

Every entry `(i, j)` in `status` is assigned an integer code (`uint8`) with strict priority **Moon occlusion -> Range -> Gimbal FOV**:

| Code | Meaning | Binary `M[i, j]` |
| --- | --- | --- |
| `0` | Self (`i == j`) | `0` |
| `1` | Visible (all 3 checks pass) | `1` |
| `2` | Blocked by Moon (`clear_los` is False) | `0` |
| `3` | Out of range (`d > R_MAX`, line of sight clear) | `0` |
| `4` | Outside gimbal FOV (clear LOS & in range, outside `theta_max`) | `0` |

---

## 3. Project Architecture

```text
constellation.py / config.py ──▶ orbits.py ──▶ gimbal.py ──▶ visibility.py ──▶ visualize.py / main.py
  (Excel or ELFO preset)        (Keplerian)   (Boresights)   (M & status)     (3D GUI or CSV/NPY/PNG)
```

| File | Responsibility |
| --- | --- |
| `config.py` | Physical constants (`R_M`, `MU_MOON`), gimbal limits, `ELFO_PRESET`, and `SimulationConfig` defaults |
| `orbits.py` | Pure NumPy two-body `KeplerianPropagator` returning `(T, N, 3)` positions `[km]` and velocities `[km/s]`, plus modular `OrbitPropagator` protocol |
| `constellation.py` | CSV/Excel loader + validation, automatic multi-plane builder, ELFO preset builder, and template exporter |
| `gimbal.py` | Local orbital frame construction, pitch/roll validation, and `(T, N, 3)` unit boresight computation |
| `visibility.py` | Vectorized single-step `(N, N)` and batch `(T, N, N)` visibility and diagnostic status computation |
| `visualize.py` | Interactive Matplotlib 3D Moon/orbit/gimbal-cone viewer, live `N × N` heatmap, sidebar configuration controls, and timeline plotter |
| `main.py` | CLI entry point (`--mode view` / `--mode export`) |
| `constellation_template.csv` | Ready-to-edit CSV input file populated with the 8-satellite ELFO baseline |
| `constellation_template.xlsx` | Ready-to-edit Excel input file populated with the 8-satellite ELFO baseline |
| `test_visibility.py` | Deterministic `unittest` suite verifying physics, geometry, asymmetry, bounds, dtypes, and CSV/Excel validation |

---

## 4. Requirements & Environment Setup (Windows PowerShell)

### Language & Runtime
- **Python 3.10+** (developed and tested on **Python 3.12.10**; uses `X | Y` union type syntax).
- **GUI backend** (included with standard Windows Python via `tkinter`) for `--mode view`; `--mode export` runs completely headlessly.

### Required Libraries
- **`numpy`** (tested with `2.5.5`) — vectorized Keplerian orbit propagation, 3D linear algebra, and `(N, N)` / `(T, N, N)` visibility matrices.
- **`matplotlib`** (tested with `3.11.2`) — interactive 3D rendering, live visibility heatmap, UI controls/sliders, and timeline PNG plots.
- **`openpyxl`** (tested with `3.1.5`) — reading and writing `.xlsx` Excel constellation files.
- **Standard library only** for everything else (`argparse`, `csv`, `dataclasses`, `math`, `pathlib`, `typing`, `unittest`).

### Setup Steps
Create the virtual environment `venv` and install the required libraries:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install numpy matplotlib openpyxl
```

Verify everything works by running the test suite:

```powershell
.\venv\Scripts\python.exe test_visibility.py
```

---

## 5. Running the Interactive 3D UI (`--mode view`)

Launch the default 2-plane × 4-satellite ELFO simulation:

```powershell
.\venv\Scripts\python.exe main.py --mode view --preset elfo --planes 2 --sats-per-plane 4 --steps 120 --dt 60
```

### What You See in the Window
- **Left Panel (3D Moon & Constellation):**
  - Gray sphere = Moon (`R_M = 1737.4 km`), blue curves = full orbital paths, orange star = selected focus satellite, translucent cyan cone = focus satellite's gimbal FOV.
  - Directed links from the focus satellite to every other satellite:
    - **Green solid line** = Visible (`1`)
    - **Red dashed line** = Blocked by Moon (`2`)
    - **Gray dotted line** = Out of range (`3`) or outside gimbal FOV (`4`)
- **Center Panel (`N × N` Binary Visibility Matrix):**
  - Green cells (`1`) indicate active directed links from Source Satellite `i` (row) to Target Satellite `j` (column).
  - The orange border highlights the focus satellite's row.
- **Bottom Bar:** `Play`/`Pause` button, `Step` time slider, and a live summary banner.
- **Right Sidebar (Live Configuration Controls):**
  - **Gimbal & Link Controls (update instantly):** `Focus Sat`, `Pointing Mode` (`along_track` / `nadir` / `cross_track`), per-satellite `Pitch [°]` and `Roll [°]`, `Apply Pitch/Roll to All Sats`, `FOV θ [°]`, `R_max`, and `h_atm`.
  - **Orbit / Constellation Config:** adjust `Planes`, `Sats/Pl`, `a [km]`, `Ecc e`, and `Inc [°]`, then click **`Apply Orbit`** to re-propagate or **`ELFO Preset`** to restore the Moonlight baseline.

---

## 6. Using CSV or Excel Input (`--input`)

You can define arbitrary custom constellations (with mixed orbits and per-satellite gimbal angles) in either a **`.csv`** or **`.xlsx`** file—one row per satellite:

| Column | Required | Allowed Values / Notes |
| --- | --- | --- |
| `semi_major_axis_km` | Yes | Positive float; perilune `a * (1 - e)` must exceed `R_M` (`1737.4 km`) |
| `eccentricity` | Yes | `0 <= e < 1` |
| `inclination_deg` | Yes | `0 <= i <= 180` |
| `raan_deg` | Yes | Any finite angle in degrees |
| `argument_of_perilune_deg` | Yes | Any finite angle in degrees |
| `mean_anomaly_deg` | Yes | Initial mean anomaly at `t = 0` in degrees |
| `pitch_deg` | No | Per-satellite gimbal pitch (`-90` to `+90`) |
| `roll_deg` | No | Per-satellite gimbal roll (`-45` to `+45`) |
| `name` | No | Optional display label (defaults to `SAT-0`, `SAT-1`, …) |

Generate a fresh CSV or Excel template anytime, edit it, and launch it:

```powershell
.\venv\Scripts\python.exe main.py --export-template constellation_template.csv
.\venv\Scripts\python.exe main.py --mode view --input constellation_template.csv --pointing-mode nadir --theta-max 55
```

(Or use `constellation_template.xlsx` for Excel format.)

---

## 7. CLI Options Reference (`main.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--mode` | `view` | `view` (interactive 3D GUI) or `export` (headless batch files) |
| `--input` | `None` | Path to `.csv` or `.xlsx` constellation file (overrides preset/auto-generation) |
| `--sheet` | `None` | Worksheet name inside an `.xlsx` file (defaults to active sheet) |
| `--preset` | `elfo` | Built-in preset (`elfo`) |
| `--planes` | `2` | Number of orbital planes |
| `--sats-per-plane` | `4` | Satellites per orbital plane |
| `--phase-offset` | `180 / sats_per_plane` | Inter-plane mean-anomaly stagger in degrees |
| `--a`, `--e`, `--inc`, `--argp` | ELFO defaults | Override semi-major axis `[km]`, eccentricity, inclination `[deg]`, or argument of perilune `[deg]` |
| `--steps` | `120` | Total number of time steps `T` |
| `--dt` | `60.0` | Time step size in seconds |
| `--r-max` | `25000.0` | Maximum communication range `[km]` |
| `--h-atm` | `0.0` | Lunar terrain/atmosphere clearance buffer `[km]` |
| `--elevation-mask` | `0.0` | Optional grazing elevation mask `[deg]` |
| `--pointing-mode` | `along_track` | `along_track`, `nadir`, or `cross_track` |
| `--theta-max` | `60.0` | Gimbal half-angle `[deg]` |
| `--pitch`, `--roll` | `None` | Global pitch/roll overrides `[deg]` |
| `--focus-sat` | `0` | Initial focus satellite index |
| `--output-dir` | `outputs` | Directory for `--mode export` files |
| `--export-template` | `None` | Write an example `.csv` or `.xlsx` template to this path and exit |

---

## 8. Headless Batch Export & Understanding `outputs/`

Run a headless batch export:

```powershell
.\venv\Scripts\python.exe main.py --mode export --preset elfo --planes 2 --sats-per-plane 4 --steps 60 --dt 10
```

This writes the following files into `outputs/`:

| File | Format | What It Contains |
| --- | --- | --- |
| `matrix_t000.csv` | CSV (`N × N`) | Binary visibility matrix at `t = 0` |
| `visibility_matrices_full.csv` | CSV (`T·N` rows) | All `M(t)` binary matrices across every step (`step, time_sec, source_sat, sat_0..sat_{N-1}`) |
| `status_matrices_full.csv` | CSV (`T·N` rows) | All diagnostic status matrices (`0..4`) across every step |
| `visibility_timeline.png` | PNG image | Time-series plot of Visible, Blocked by Moon, Out of Range, and Outside FOV link counts |
| `visibility_matrices.npy` | NumPy binary | Full `(T, N, N)` `uint8` visibility array for fast Python analysis |
| `status_matrices.npy` | NumPy binary | Full `(T, N, N)` `uint8` status array for fast Python analysis |

> **Tip:** `.npy` files are compact NumPy binary arrays (not plain text). To inspect them in Python:
> ```powershell
> .\venv\Scripts\python.exe -c "import numpy as np; M = np.load('outputs/visibility_matrices.npy'); print(M.shape, M.dtype); print(M[0])"
> ```

---

## 9. Extending the Propagator

`orbits.py` defines an `OrbitPropagator` protocol (`propagate(satellites, times_sec) -> Ephemeris`). To replace the analytical two-body Keplerian model with a higher-fidelity lunar gravity (`J2`/spherical harmonics, third-body Earth/Sun perturbations) or external SPICE/OEM ephemeris reader, implement a class with the same `.propagate(satellites, times_sec)` signature returning `(T, N, 3)` Moon-centered positions `[km]` and velocities `[km/s]`.
