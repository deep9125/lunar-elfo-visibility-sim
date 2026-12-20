"""Constellation builders and Excel/CSV loaders for lunar satellite orbits."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Sequence

import openpyxl

from config import (
    ELFO_PRESET,
    PITCH_MAX_DEG,
    PITCH_MIN_DEG,
    PRESETS,
    R_M,
    ROLL_MAX_DEG,
    ROLL_MIN_DEG,
    OrbitalPreset,
)
from orbits import OrbitalElements

REQUIRED_EXCEL_COLUMNS: tuple[str, ...] = (
    "semi_major_axis_km",
    "eccentricity",
    "inclination_deg",
    "raan_deg",
    "argument_of_perilune_deg",
    "mean_anomaly_deg",
)

OPTIONAL_EXCEL_COLUMNS: tuple[str, ...] = (
    "pitch_deg",
    "roll_deg",
    "name",
)


def validate_orbital_elements(
    elem: OrbitalElements,
    row_label: str = "satellite",
    moon_radius_km: float = R_M,
) -> None:
    """Validate physical and gimbal bounds for a single satellite definition."""
    numeric_fields = (
        ("semi_major_axis_km", elem.semi_major_axis_km),
        ("eccentricity", elem.eccentricity),
        ("inclination_deg", elem.inclination_deg),
        ("raan_deg", elem.raan_deg),
        ("argument_of_perilune_deg", elem.argument_of_perilune_deg),
        ("mean_anomaly_deg", elem.mean_anomaly_deg),
    )
    for field_name, val in numeric_fields:
        if not math.isfinite(val):
            raise ValueError(f"{row_label}: '{field_name}' must be a finite number, got {val!r}.")

    if elem.semi_major_axis_km <= 0.0:
        raise ValueError(
            f"{row_label}: 'semi_major_axis_km' must be positive, got {elem.semi_major_axis_km}."
        )
    if not (0.0 <= elem.eccentricity < 1.0):
        raise ValueError(
            f"{row_label}: 'eccentricity' must satisfy 0 <= e < 1, got {elem.eccentricity}."
        )
    perilune_km = elem.semi_major_axis_km * (1.0 - elem.eccentricity)
    if perilune_km <= moon_radius_km:
        raise ValueError(
            f"{row_label}: perilune radius a*(1-e) = {perilune_km:.2f} km must exceed "
            f"Moon radius {moon_radius_km:.2f} km."
        )
    if not (0.0 <= elem.inclination_deg <= 180.0):
        raise ValueError(
            f"{row_label}: 'inclination_deg' must be in [0, 180], got {elem.inclination_deg}."
        )

    if elem.pitch_deg is not None:
        if not math.isfinite(elem.pitch_deg) or not (PITCH_MIN_DEG <= elem.pitch_deg <= PITCH_MAX_DEG):
            raise ValueError(
                f"{row_label}: 'pitch_deg' must be in [{PITCH_MIN_DEG}, {PITCH_MAX_DEG}], "
                f"got {elem.pitch_deg}."
            )
    if elem.roll_deg is not None:
        if not math.isfinite(elem.roll_deg) or not (ROLL_MIN_DEG <= elem.roll_deg <= ROLL_MAX_DEG):
            raise ValueError(
                f"{row_label}: 'roll_deg' must be in [{ROLL_MIN_DEG}, {ROLL_MAX_DEG}], "
                f"got {elem.roll_deg}."
            )


def _parse_float(value: object, col_name: str, row_idx: int) -> float:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValueError(f"Row {row_idx}: missing required value for '{col_name}'.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Row {row_idx}: invalid numeric value {value!r} for '{col_name}'."
        ) from exc


def _parse_optional_float(value: object, col_name: str, row_idx: int) -> float | None:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Row {row_idx}: invalid numeric value {value!r} for optional '{col_name}'."
        ) from exc


def _parse_constellation_rows(
    rows: Sequence[Sequence[object]],
    source_name: str,
    moon_radius_km: float = R_M,
) -> list[OrbitalElements]:
    """Validate header columns and parse satellite rows from a tabular source."""
    if not rows:
        raise ValueError(f"Input file {source_name} is empty.")

    raw_headers = rows[0]
    header_map: dict[str, int] = {}
    for idx, h in enumerate(raw_headers):
        if h is not None and str(h).strip() != "":
            header_map[str(h).strip().lower()] = idx

    missing_cols = [col for col in REQUIRED_EXCEL_COLUMNS if col not in header_map]
    if missing_cols:
        raise ValueError(
            f"Input file {source_name} is missing required columns: {missing_cols}. "
            f"Required columns are: {list(REQUIRED_EXCEL_COLUMNS)}"
        )

    satellites: list[OrbitalElements] = []
    for row_num, row in enumerate(rows[1:], start=2):
        if row is None or all(cell is None or (isinstance(cell, str) and cell.strip() == "") for cell in row):
            continue

        def get_cell(col: str) -> object:
            col_idx = header_map.get(col)
            if col_idx is None or col_idx >= len(row):
                return None
            return row[col_idx]

        a = _parse_float(get_cell("semi_major_axis_km"), "semi_major_axis_km", row_num)
        e = _parse_float(get_cell("eccentricity"), "eccentricity", row_num)
        inc = _parse_float(get_cell("inclination_deg"), "inclination_deg", row_num)
        raan = _parse_float(get_cell("raan_deg"), "raan_deg", row_num)
        argp = _parse_float(
            get_cell("argument_of_perilune_deg"), "argument_of_perilune_deg", row_num
        )
        m0 = _parse_float(get_cell("mean_anomaly_deg"), "mean_anomaly_deg", row_num)
        pitch = _parse_optional_float(get_cell("pitch_deg"), "pitch_deg", row_num)
        roll = _parse_optional_float(get_cell("roll_deg"), "roll_deg", row_num)
        raw_name = get_cell("name")
        sat_name = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else f"SAT-{len(satellites)}"

        elem = OrbitalElements(
            semi_major_axis_km=a,
            eccentricity=e,
            inclination_deg=inc,
            raan_deg=raan,
            argument_of_perilune_deg=argp,
            mean_anomaly_deg=m0,
            pitch_deg=pitch,
            roll_deg=roll,
            name=sat_name,
        )
        validate_orbital_elements(elem, row_label=f"Row {row_num} ({sat_name})", moon_radius_km=moon_radius_km)
        satellites.append(elem)

    if not satellites:
        raise ValueError(f"Input file {source_name} contains headers but no satellite rows.")

    return satellites


def load_constellation_from_excel(
    excel_path: str | Path,
    sheet_name: str | None = None,
    moon_radius_km: float = R_M,
) -> list[OrbitalElements]:
    """Load one satellite per row from an Excel (.xlsx) workbook."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Excel input file not found: {path}")

    wb = openpyxl.load_workbook(path, data_only=True)
    try:
        if sheet_name is not None:
            if sheet_name not in wb.sheetnames:
                raise ValueError(
                    f"Worksheet '{sheet_name}' not found in {path.name}. "
                    f"Available sheets: {wb.sheetnames}"
                )
            ws = wb[sheet_name]
        else:
            ws = wb.active

        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    return _parse_constellation_rows(rows, source_name=path.name, moon_radius_km=moon_radius_km)


def load_constellation_from_csv(
    csv_path: str | Path,
    moon_radius_km: float = R_M,
) -> list[OrbitalElements]:
    """Load one satellite per row from a CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV input file not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))

    return _parse_constellation_rows(rows, source_name=path.name, moon_radius_km=moon_radius_km)


def load_constellation_from_file(
    input_path: str | Path,
    sheet_name: str | None = None,
    moon_radius_km: float = R_M,
) -> list[OrbitalElements]:
    """Load satellites from either a .csv or .xlsx constellation file."""
    path = Path(input_path)
    if path.suffix.lower() == ".csv":
        return load_constellation_from_csv(path, moon_radius_km=moon_radius_km)
    return load_constellation_from_excel(path, sheet_name=sheet_name, moon_radius_km=moon_radius_km)


def generate_constellation(
    num_planes: int,
    sats_per_plane: int,
    semi_major_axis_km: float,
    eccentricity: float,
    inclination_deg: float,
    argument_of_perilune_deg: float,
    raan_values_deg: Sequence[float] | None = None,
    inter_plane_phase_offset_deg: float | None = None,
    default_pitch_deg: float | None = None,
    default_roll_deg: float | None = None,
    moon_radius_km: float = R_M,
) -> list[OrbitalElements]:
    """Generate a multi-plane constellation evenly spaced in mean anomaly and RAAN."""
    if num_planes <= 0:
        raise ValueError(f"num_planes must be >= 1, got {num_planes}")
    if sats_per_plane <= 0:
        raise ValueError(f"sats_per_plane must be >= 1, got {sats_per_plane}")

    if raan_values_deg is not None and len(raan_values_deg) > 0:
        if len(raan_values_deg) != num_planes:
            raise ValueError(
                f"Expected {num_planes} RAAN values, got {len(raan_values_deg)}: {list(raan_values_deg)}"
            )
        raans = [float(r) % 360.0 for r in raan_values_deg]
    else:
        raans = [(p * 360.0 / num_planes) % 360.0 for p in range(num_planes)]

    if inter_plane_phase_offset_deg is None:
        phase_step = 180.0 / sats_per_plane if num_planes > 1 else 0.0
    else:
        phase_step = float(inter_plane_phase_offset_deg)

    ma_step = 360.0 / sats_per_plane
    satellites: list[OrbitalElements] = []

    for p_idx, raan in enumerate(raans):
        plane_phase = (p_idx * phase_step) % 360.0
        for s_idx in range(sats_per_plane):
            m0 = (plane_phase + s_idx * ma_step) % 360.0
            sat_name = f"P{p_idx + 1}-S{s_idx + 1}"
            elem = OrbitalElements(
                semi_major_axis_km=float(semi_major_axis_km),
                eccentricity=float(eccentricity),
                inclination_deg=float(inclination_deg),
                raan_deg=raan,
                argument_of_perilune_deg=float(argument_of_perilune_deg),
                mean_anomaly_deg=m0,
                pitch_deg=default_pitch_deg,
                roll_deg=default_roll_deg,
                name=sat_name,
            )
            validate_orbital_elements(elem, row_label=sat_name, moon_radius_km=moon_radius_km)
            satellites.append(elem)

    return satellites


def generate_preset_constellation(
    preset_name: str = "elfo",
    num_planes: int | None = None,
    sats_per_plane: int | None = None,
    inter_plane_phase_offset_deg: float | None = None,
    semi_major_axis_km: float | None = None,
    eccentricity: float | None = None,
    inclination_deg: float | None = None,
    argument_of_perilune_deg: float | None = None,
    default_pitch_deg: float | None = None,
    default_roll_deg: float | None = None,
    moon_radius_km: float = R_M,
) -> list[OrbitalElements]:
    """Generate satellites from a named orbital preset (default: ESA Moonlight ELFO)."""
    key = preset_name.strip().lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {list(PRESETS.keys())}")
    preset: OrbitalPreset = PRESETS[key]

    planes = preset.default_num_planes if num_planes is None else num_planes
    spp = preset.default_sats_per_plane if sats_per_plane is None else sats_per_plane

    raans: Sequence[float] | None = None
    if preset.raan_values_deg is not None and len(preset.raan_values_deg) == planes:
        raans = preset.raan_values_deg

    phase = (
        preset.inter_plane_phase_offset_deg
        if inter_plane_phase_offset_deg is None
        else inter_plane_phase_offset_deg
    )

    return generate_constellation(
        num_planes=planes,
        sats_per_plane=spp,
        semi_major_axis_km=preset.semi_major_axis_km if semi_major_axis_km is None else semi_major_axis_km,
        eccentricity=preset.eccentricity if eccentricity is None else eccentricity,
        inclination_deg=preset.inclination_deg if inclination_deg is None else inclination_deg,
        argument_of_perilune_deg=(
            preset.argument_of_perilune_deg
            if argument_of_perilune_deg is None
            else argument_of_perilune_deg
        ),
        raan_values_deg=raans,
        inter_plane_phase_offset_deg=phase,
        default_pitch_deg=default_pitch_deg,
        default_roll_deg=default_roll_deg,
        moon_radius_km=moon_radius_km,
    )


def export_constellation_template(
    output_path: str | Path,
    satellites: Sequence[OrbitalElements] | None = None,
) -> Path:
    """Write an example Excel (.xlsx) or CSV (.csv) template populated with the ELFO preset."""
    if satellites is None:
        satellites = generate_preset_constellation(
            preset_name=ELFO_PRESET.name,
            num_planes=ELFO_PRESET.default_num_planes,
            sats_per_plane=ELFO_PRESET.default_sats_per_plane,
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    headers = [
        "name",
        "semi_major_axis_km",
        "eccentricity",
        "inclination_deg",
        "raan_deg",
        "argument_of_perilune_deg",
        "mean_anomaly_deg",
        "pitch_deg",
        "roll_deg",
    ]
    data_rows = [
        [
            sat.name or f"SAT-{idx}",
            sat.semi_major_axis_km,
            sat.eccentricity,
            sat.inclination_deg,
            sat.raan_deg,
            sat.argument_of_perilune_deg,
            sat.mean_anomaly_deg,
            0.0 if sat.pitch_deg is None else sat.pitch_deg,
            0.0 if sat.roll_deg is None else sat.roll_deg,
        ]
        for idx, sat in enumerate(satellites)
    ]

    if path.suffix.lower() == ".csv":
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(headers)
            writer.writerows(data_rows)
        return path

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Constellation"
    ws.append(headers)
    for row in data_rows:
        ws.append(row)

    wb.save(path)
    wb.close()
    return path
