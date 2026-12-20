"""Deterministic verification suite for constellation, gimbal, orbits, and visibility."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import openpyxl

from config import ELFO_PRESET, MU_MOON, R_M
from constellation import (
    export_constellation_template,
    generate_preset_constellation,
    load_constellation_from_csv,
    load_constellation_from_excel,
    load_constellation_from_file,
)
from gimbal import compute_boresights, validate_gimbal_angles
from orbits import propagate_keplerian
from visibility import (
    STATUS_BLOCKED_BY_MOON,
    STATUS_OUT_OF_RANGE,
    STATUS_OUTSIDE_FOV,
    STATUS_SELF,
    STATUS_VISIBLE,
    compute_visibility_batch,
    compute_visibility_step,
)


class TestLunarVisibility(unittest.TestCase):
    def test_opposite_sides_of_moon_blocked(self) -> None:
        """Two satellites on opposite sides of the Moon must be blocked with M=0, status=2."""
        pos = np.array([[3000.0, 0.0, 0.0], [-3000.0, 0.0, 0.0]])
        boresights = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        M, status = compute_visibility_step(
            positions_km=pos,
            boresights=boresights,
            r_max_km=20000.0,
            theta_max_deg=60.0,
            moon_radius_km=R_M,
            h_atm_km=0.0,
        )

        self.assertEqual(M.dtype, np.uint8)
        self.assertEqual(status.dtype, np.uint8)
        self.assertEqual(M.shape, (2, 2))
        self.assertEqual(status.shape, (2, 2))
        self.assertEqual(M[0, 1], 0)
        self.assertEqual(M[1, 0], 0)
        self.assertEqual(status[0, 1], STATUS_BLOCKED_BY_MOON)
        self.assertEqual(status[1, 0], STATUS_BLOCKED_BY_MOON)
        self.assertEqual(M[0, 0], 0)
        self.assertEqual(M[1, 1], 0)
        self.assertEqual(status[0, 0], STATUS_SELF)
        self.assertEqual(status[1, 1], STATUS_SELF)

    def test_occlusion_takes_priority_over_range(self) -> None:
        """When a link is both blocked by the Moon and out of range, status must be 2."""
        pos = np.array([[5000.0, 0.0, 0.0], [-5000.0, 0.0, 0.0]])
        boresights = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        M, status = compute_visibility_step(
            positions_km=pos,
            boresights=boresights,
            r_max_km=2000.0,  # d = 10000 > r_max
            theta_max_deg=45.0,
        )
        self.assertEqual(M[0, 1], 0)
        self.assertEqual(status[0, 1], STATUS_BLOCKED_BY_MOON)

    def test_clear_los_within_range_and_fov(self) -> None:
        """Two satellites with clear LOS, within range, and inside gimbal cone yield M=1, status=1."""
        pos = np.array([[3000.0, 0.0, 0.0], [3000.0, 4000.0, 0.0]])
        boresights = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])

        M, status = compute_visibility_step(
            positions_km=pos,
            boresights=boresights,
            r_max_km=5000.0,
            theta_max_deg=30.0,
        )
        self.assertEqual(M[0, 1], 1)
        self.assertEqual(M[1, 0], 1)
        self.assertEqual(status[0, 1], STATUS_VISIBLE)
        self.assertEqual(status[1, 0], STATUS_VISIBLE)

    def test_directed_asymmetry(self) -> None:
        """Satellite 0 points toward satellite 1 while satellite 1 points away."""
        pos = np.array([[3000.0, 0.0, 0.0], [3000.0, 4000.0, 0.0]])
        # Sat 0 looks +Y (toward sat 1); Sat 1 also looks +Y (away from sat 0)
        boresights = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])

        M, status = compute_visibility_step(
            positions_km=pos,
            boresights=boresights,
            r_max_km=10000.0,
            theta_max_deg=45.0,
        )
        self.assertEqual(M[0, 1], 1)
        self.assertEqual(status[0, 1], STATUS_VISIBLE)
        self.assertEqual(M[1, 0], 0)
        self.assertEqual(status[1, 0], STATUS_OUTSIDE_FOV)

    def test_out_of_range_status(self) -> None:
        """Clear-LOS pair exceeding R_MAX yields M=0 and status=3."""
        pos = np.array([[4000.0, 0.0, 0.0], [4000.0, 10000.0, 0.0]])
        boresights = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])

        M, status = compute_visibility_step(
            positions_km=pos,
            boresights=boresights,
            r_max_km=8000.0,
            theta_max_deg=45.0,
        )
        self.assertEqual(M[0, 1], 0)
        self.assertEqual(M[1, 0], 0)
        self.assertEqual(status[0, 1], STATUS_OUT_OF_RANGE)
        self.assertEqual(status[1, 0], STATUS_OUT_OF_RANGE)

    def test_gimbal_limits_and_unit_boresights(self) -> None:
        """Verify pitch/roll mechanical bounds and unit boresight vectors across all pointing modes."""
        with self.assertRaises(ValueError):
            validate_gimbal_angles(np.array([95.0]), np.array([0.0]))
        with self.assertRaises(ValueError):
            validate_gimbal_angles(np.array([-91.0]), np.array([0.0]))
        with self.assertRaises(ValueError):
            validate_gimbal_angles(np.array([0.0]), np.array([46.0]))
        with self.assertRaises(ValueError):
            validate_gimbal_angles(np.array([0.0]), np.array([-46.0]))

        sats = generate_preset_constellation("elfo", num_planes=2, sats_per_plane=4)
        pos, vel = propagate_keplerian(sats, dt_sec=60.0, total_steps=10, mu_moon_km3_s2=MU_MOON)
        self.assertEqual(pos.shape, (10, 8, 3))
        self.assertEqual(vel.shape, (10, 8, 3))

        pitch = np.array([-90.0, -45.0, 0.0, 30.0, 90.0, 15.0, -10.0, 0.0])
        roll = np.array([-45.0, -20.0, 0.0, 20.0, 45.0, -15.0, 10.0, 0.0])

        for mode in ("along_track", "nadir", "cross_track"):
            b = compute_boresights(pos, vel, pointing_mode=mode, pitch_deg=pitch, roll_deg=roll)
            self.assertEqual(b.shape, (10, 8, 3))
            norms = np.linalg.norm(b, axis=-1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-10)

        # Verify zero pitch/roll aligns with exact expected vectors
        b_nadir = compute_boresights(pos, vel, pointing_mode="nadir", pitch_deg=0.0, roll_deg=0.0)
        expected_nadir = -pos / np.linalg.norm(pos, axis=-1, keepdims=True)
        np.testing.assert_allclose(b_nadir, expected_nadir, atol=1e-10)

        b_along = compute_boresights(pos, vel, pointing_mode="along_track", pitch_deg=0.0, roll_deg=0.0)
        expected_along = vel / np.linalg.norm(vel, axis=-1, keepdims=True)
        np.testing.assert_allclose(b_along, expected_along, atol=1e-10)

    def test_batch_shapes_dtypes_and_diagonals(self) -> None:
        """Batch helper must return (T, N, N) uint8 arrays with zeroed diagonals."""
        sats = generate_preset_constellation("elfo", num_planes=2, sats_per_plane=3)
        pos, vel = propagate_keplerian(sats, dt_sec=120.0, total_steps=15)
        b = compute_boresights(pos, vel, pointing_mode="along_track")

        M_batch, status_batch = compute_visibility_batch(
            positions_km=pos,
            boresights=b,
            r_max_km=25000.0,
            theta_max_deg=60.0,
        )

        self.assertEqual(M_batch.shape, (15, 6, 6))
        self.assertEqual(status_batch.shape, (15, 6, 6))
        self.assertEqual(M_batch.dtype, np.uint8)
        self.assertEqual(status_batch.dtype, np.uint8)

        diag_idx = np.arange(6)
        self.assertTrue(np.all(M_batch[:, diag_idx, diag_idx] == 0))
        self.assertTrue(np.all(status_batch[:, diag_idx, diag_idx] == STATUS_SELF))

        # Batch must match single-step results at every t
        for t in range(15):
            M_t, st_t = compute_visibility_step(pos[t], b[t], r_max_km=25000.0, theta_max_deg=60.0)
            np.testing.assert_array_equal(M_batch[t], M_t)
            np.testing.assert_array_equal(status_batch[t], st_t)

    def test_elfo_preset_and_excel_roundtrip(self) -> None:
        """ELFO preset geometry and Excel export/import validation."""
        sats = generate_preset_constellation("elfo", num_planes=2, sats_per_plane=4)
        self.assertEqual(len(sats), 8)
        self.assertEqual(sats[0].semi_major_axis_km, ELFO_PRESET.semi_major_axis_km)
        self.assertEqual(sats[0].eccentricity, ELFO_PRESET.eccentricity)
        self.assertEqual(sats[0].raan_deg, 0.0)
        self.assertEqual(sats[4].raan_deg, 180.0)
        # Plane 2 staggered by 45 deg relative to Plane 1
        self.assertEqual([s.mean_anomaly_deg for s in sats[:4]], [0.0, 90.0, 180.0, 270.0])
        self.assertEqual([s.mean_anomaly_deg for s in sats[4:]], [45.0, 135.0, 225.0, 315.0])

        with tempfile.TemporaryDirectory() as tmpdir:
            xlsx_path = Path(tmpdir) / "test_constellation.xlsx"
            export_constellation_template(xlsx_path, sats)
            loaded = load_constellation_from_excel(xlsx_path)
            self.assertEqual(len(loaded), 8)
            self.assertEqual(loaded[0].semi_major_axis_km, sats[0].semi_major_axis_km)

            # Missing required column error check
            bad_path = Path(tmpdir) / "missing_col.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.append(["semi_major_axis_km", "eccentricity"])
            ws.append([9750.7, 0.70])
            wb.save(bad_path)
            wb.close()
            with self.assertRaises(ValueError):
                load_constellation_from_excel(bad_path)

            # CSV template roundtrip & unified loader check
            csv_path = Path(tmpdir) / "test_constellation.csv"
            export_constellation_template(csv_path, sats)
            loaded_csv = load_constellation_from_csv(csv_path)
            loaded_auto = load_constellation_from_file(csv_path)
            self.assertEqual(len(loaded_csv), 8)
            self.assertEqual(len(loaded_auto), 8)
            self.assertEqual(loaded_csv[0].semi_major_axis_km, sats[0].semi_major_axis_km)
            self.assertEqual(loaded_csv[4].raan_deg, 180.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
