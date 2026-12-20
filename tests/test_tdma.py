"""Check the installed TDMA solver and the plotting integration used by this project."""

from importlib.metadata import distribution
from inspect import getfile
from io import BytesIO
from pathlib import Path
import sys
import unittest

import exergy_conduction
import numpy as np


RTOL = 1e-12
ATOL = 1e-11


class TDMATest(unittest.TestCase):
    """Compare public thermal steps to stationary profiles and one transient mode."""

    def assert_profile(self, actual: np.ndarray, expected: np.ndarray) -> float:
        """Reject malformed, masked, or nonfinite results and return the maximum absolute error."""
        self.assertEqual(actual.shape, expected.shape)
        self.assertFalse(np.ma.is_masked(actual), "masked TDMA output")
        self.assertTrue(np.isfinite(actual).all(), "non-finite TDMA output")
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False)
        return float(np.max(np.abs(actual - expected)))

    def test_stationary_profiles(self) -> None:
        """Fixed boundaries preserve the original flat and linear validation sweep."""
        rng = np.random.default_rng(1219)
        executed = 0
        max_error = 0.0
        for count in (3, 8, 21):
            slab = exergy_conduction.Construction(
                [exergy_conduction.Layer(0.2, 0.2 / count, 1.35, 910, 1950)]
            )
            position = (np.arange(count) + 0.5) / count
            for step in (1.0, 60.0, 3600.0):
                boundary_pairs = [(20.0, 20.0), *rng.uniform(-10, 35, (10, 2))]
                for left, right in boundary_pairs:
                    with self.subTest(seed=1219, cells=count, seconds=step, left=left, right=right):
                        expected = left + (right - left) * position
                        actual = slab.TDMA(expected.copy(), left, right, step)
                        executed += 1
                        max_error = max(max_error, self.assert_profile(actual, expected))

        self.assertEqual(executed, 99)
        print(
            f"TDMA stationary profiles: {executed} cases, max absolute error {max_error:.6e}",
            flush=True,
        )

    def test_transient_dirichlet_mode(self) -> None:
        """One Crank–Nicolson step damps a three-cell mode with equal fixed boundaries."""
        thickness, dx = 0.2, 0.2 / 3
        conductivity, heat_capacity, density = 1.35, 910, 1950
        boundary, step = 20.0, 3600.0
        slab = exergy_conduction.Construction(
            [exergy_conduction.Layer(thickness, dx, conductivity, heat_capacity, density)]
        )
        # The first cell-centered Dirichlet sine mode is proportional to (1, 2, 1).
        # Its discrete Laplacian eigenvalue is -1 / dx**2.
        mode = np.array([1.0, 2.0, 1.0])
        half_ratio = conductivity * step / (2 * density * heat_capacity * dx**2)
        expected = boundary + ((1.0 - half_ratio) / (1.0 + half_ratio)) * mode
        actual = slab.TDMA(boundary + mode, boundary, boundary, step)

        max_error = self.assert_profile(actual, expected)
        print(f"TDMA transient mode: 1 case, max absolute error {max_error:.6e}", flush=True)


class InstalledPackageTest(unittest.TestCase):
    """Exercise the wheel import and the public plotting API used by the figures."""

    def test_solver_import_comes_from_installed_distribution(self) -> None:
        """Reject either checkout copy shadowing the installed package and solver."""
        package = distribution("exergy-conduction")
        installed_files = {file.as_posix() for file in package.files or ()}
        for path, filename in (
            ("exergy_conduction/__init__.py", getfile(exergy_conduction)),
            ("exergy_conduction/main.py", getfile(exergy_conduction.Construction)),
        ):
            with self.subTest(path=path):
                self.assertIn(path, installed_files)
                installed = Path(package.locate_file(path)).resolve()
                self.assertTrue(installed.is_relative_to(Path(sys.prefix).resolve()))
                self.assertEqual(Path(filename).resolve(), installed)
                print(f"Installed {path}: {installed}", flush=True)

    def test_dartwork_style_renders_headless(self) -> None:
        """Apply the research figure style and render a PNG without a display."""
        import dartwork_mpl
        import matplotlib.pyplot as plt

        with plt.rc_context():
            plt.rcParams["axes.linewidth"] = 1.0
            dartwork_mpl.use_dmpl_style()
            self.assertEqual(plt.rcParams["axes.linewidth"], 0.3)
            figure, axes = plt.subplots(figsize=(2, 2))
            try:
                axes.imshow([[20, 21], [21, 22]], cmap="dm.BuPu")
                with BytesIO() as png:
                    figure.savefig(png, format="png")
                    self.assertEqual(png.getvalue()[:8], b"\x89PNG\r\n\x1a\n")
            finally:
                plt.close(figure)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun == 0 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
