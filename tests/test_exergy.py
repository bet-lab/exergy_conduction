"""Check conduction and exergy results of the installed solver against independent physics."""

from contextlib import redirect_stdout
from decimal import Decimal, localcontext
from io import StringIO
import itertools
import math
import re
import unittest
import warnings

from exergy_conduction import Construction, Layer, time_steps
import numpy as np
import pandas as pd


KELVIN = 273.15
DAY = 86400


def solve(
    wall: Construction,
    left: np.ndarray,
    right: np.ndarray,
    initial: float,
    dt: float,
    environment: float = 10.0,
    method: str = "crank-nicolson",
) -> dict:
    """Run the unsteady solver with a constant environment temperature and return its results."""
    wall.solve_unsteady_exergy_conduction(
        np.full(len(left), environment), left, right, initial, dt, method=method
    )
    return wall.results["unsteady"]


def layered_wall() -> Construction:
    """Return a plaster, insulation and concrete wall with air films on both faces."""
    wall = Construction(
        [
            Layer(0.02, 0.01, 0.7, 1000, 1800),
            Layer(0.10, 0.01, 0.04, 1030, 30),
            Layer(0.15, 0.01, 1.4, 880, 2400),
        ]
    )
    wall.boundary_layer(25.0, 8.0)
    return wall


class HarmonicSlab:
    """Exact periodic solution of a 20 cm concrete slab with a daily sine on its left face.

    The left face follows a sine of 10 K about 20 degC and the right face stays at 20 degC. The
    temperature is Im(A sinh(m (L - x)) / sinh(m L) exp(i w t)) with m = sqrt(i w / alpha).
    """

    thickness, conductivity, capacity, density = 0.2, 1.4, 880, 2400
    amplitude, omega, dx = 10.0, 2 * np.pi / DAY, 0.01

    def wall(self) -> Construction:
        """Return the slab in 1 cm cells without air films."""
        return Construction(
            [Layer(self.thickness, self.dx, self.conductivity, self.capacity, self.density)]
        )

    def left_face(self, t: np.ndarray) -> np.ndarray:
        """Return the temperature of the left face [degC] at the given times [s]."""
        return 20 + self.amplitude * np.sin(self.omega * t)

    def fields(self, x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return exact temperature [K] and heat flux [W/m2] on a (time, position) grid."""
        root = np.sqrt(1j * self.omega * self.density * self.capacity / self.conductivity)
        phase = self.amplitude * np.exp(1j * self.omega * t)[:, None] / np.sinh(root * self.thickness)
        temperature = 20 + KELVIN + (phase * np.sinh(root * (self.thickness - x))).imag
        flux = (self.conductivity * root * phase * np.cosh(root * (self.thickness - x))).imag
        return temperature, flux

    def errors(self, result: dict, rows: slice, dt: float) -> tuple[float, float, float]:
        """Compare one day of results with an environment of 10 degC with the exact solution.

        Returns the largest temperature error [K] and the relative errors of the flux at the left
        face and of the daily exergy consumption, which is integrated from the exact entropy
        generation on a fine grid.
        """
        time = np.arange(DAY // dt) * dt
        cells = result["T"].shape[1]
        temperature, _ = self.fields((np.arange(cells) + 0.5) * self.dx, time)
        _, flux = self.fields(np.array([0.0]), time)
        flux_error = np.abs(result["q_in"][rows, 0] - flux[:, 0]).max() / np.abs(flux).max()

        fine_x = (np.arange(400) + 0.5) * self.thickness / 400
        fine_t = (np.arange(1440) + 0.5) * DAY / 1440
        fine_temperature, fine_flux = self.fields(fine_x, fine_t)
        entropy = fine_flux**2 / (self.conductivity * fine_temperature**2)
        expected = (10 + KELVIN) * entropy.sum() * (self.thickness / 400) * (DAY / 1440)
        exergy_error = abs(result["CXcR"][rows].sum() * dt / expected - 1)
        return np.abs(result["T"][rows] - temperature).max(), flux_error, exergy_error


class UnsteadyConductionTest(unittest.TestCase):
    """Compare transient temperatures, fluxes and exergy with solutions the solver does not use."""

    def test_daily_cycle_matches_the_analytical_harmonic_solution(self) -> None:
        """Ten-minute steps reproduce the exact periodic slab solution on the fifth day."""
        slab, dt = HarmonicSlab(), 600
        time = np.arange(5 * DAY // dt + 1) * dt
        result = solve(slab.wall(), slab.left_face(time), np.full(len(time), 20.0), 20.0, dt)
        last_day = slice(4 * DAY // dt, 5 * DAY // dt)
        temperature_error, flux_error, exergy_error = slab.errors(result, last_day, dt)
        print(
            f"Harmonic slab: temperature error {temperature_error:.4f} K, "
            f"surface flux {flux_error:.3%}, daily exergy {exergy_error:.3%}",
            flush=True,
        )
        self.assertLess(temperature_error, 0.02)
        self.assertLess(flux_error, 0.01)
        self.assertLess(exergy_error, 0.01)

    def test_every_step_conserves_energy_in_every_cell(self) -> None:
        """Heat stored over a step equals the net reported heat flux, for seeded random walls.

        The first Crank-Nicolson step is excluded because that method reports zero flux at the
        initial time.
        """
        rng = np.random.default_rng(20261222)
        worst = dict.fromkeys(("crank-nicolson", "exact"), 0.0)
        for case in range(24):
            layers = [
                Layer(
                    dx * cells,
                    dx,
                    rng.uniform(0.03, 3),
                    rng.uniform(700, 1500),
                    rng.uniform(20, 2500),
                )
                for dx, cells in zip(rng.choice([0.005, 0.01, 0.02], 3), rng.integers(2, 7, 3))
            ][: rng.integers(1, 4)]
            wall = Construction(layers)
            films = [None if rng.random() < 0.3 else rng.uniform(2, 40) for _ in range(2)]
            wall.boundary_layer(*films)
            dt = float(rng.choice([30, 600, 3600]))
            left, right = 15 + rng.normal(0, 2, (2, 40)).cumsum(axis=1)
            for method, first in (("crank-nicolson", 1), ("exact", 0)):
                with self.subTest(case=case, cells=wall.DN, films=films, dt=dt, method=method):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        result = solve(wall, left, right, 15.0, dt, method=method)
                    stored = wall.C * wall.dx * np.diff(result["T"], axis=0)
                    net = dt * (result["q_in_half"] - result["q_out_half"])[:-1]
                    scale = np.abs(dt * result["q_in_half"]).max()
                    error = np.abs(stored - net)[first:].max() / scale
                    worst[method] = max(worst[method], error)
                    self.assertLess(error, 1e-9)
        print(f"Energy balance: 24 walls, worst relative residuals {worst}", flush=True)

    def test_a_longer_run_starts_with_the_shorter_one(self) -> None:
        """Every row, the last one included, only depends on the boundary up to its own step."""
        left, right = 15 + np.random.default_rng(21).normal(0, 3, (2, 30)).cumsum(axis=1)
        for method in ("crank-nicolson", "exact"):
            with self.subTest(method=method):
                longer = solve(layered_wall(), left, right, 12.0, 600, method=method)
                shorter = solve(layered_wall(), left[:-5], right[:-5], 12.0, 600, method=method)
                for key, value in shorter.items():
                    if isinstance(value, np.ndarray):
                        self.assertEqual(len(value), 24)
                        np.testing.assert_allclose(value, longer[key][:24], rtol=0, atol=1e-9, err_msg=key)

    def test_solver_repeats_the_public_tdma_step(self) -> None:
        """Every row equals one TDMA call on the row before it with the mean boundary temperatures."""
        wall = layered_wall()
        left, right = 15 + np.random.default_rng(7).normal(0, 3, (2, 50)).cumsum(axis=1)
        temperature = solve(wall, left, right, 12.0, 600)["T"]
        for n in range(len(temperature) - 1):
            means = [(side[n] + side[n + 1]) / 2 + KELVIN for side in (left, right)]
            expected = wall.TDMA(temperature[n], *means, 600)
            np.testing.assert_allclose(temperature[n + 1], expected, rtol=0, atol=1e-10)

    def test_surface_temperatures_follow_from_the_reported_fluxes(self) -> None:
        """Each surface lies half a cell resistance from its node, and both sides of an interface agree."""
        wall = layered_wall()
        left, right = 15 + np.random.default_rng(11).normal(0, 3, (2, 50)).cumsum(axis=1)
        result = solve(wall, left, right, 12.0, 600)
        later = {key: value[1:] for key, value in result.items() if isinstance(value, np.ndarray)}
        to_surface = wall.R / 2
        close = {"rtol": 0, "atol": 1e-9}
        np.testing.assert_allclose(later["T_L"] - later["T"], later["q_in"] * to_surface, **close)
        np.testing.assert_allclose(later["T"] - later["T_R"], later["q_out"] * to_surface, **close)
        np.testing.assert_allclose(later["T_R"][:, :-1], later["T_L"][:, 1:], **close)
        air_to_surface = left[1:-1] + KELVIN - later["T_L"][:, 0]
        np.testing.assert_allclose(air_to_surface, later["q_in"][:, 0] / 25, **close)
        np.testing.assert_allclose(later["q"], (later["q_in"] + later["q_out"]) / 2, **close)

    def test_direct_attributes_repeat_the_results(self) -> None:
        """The attributes kept for older scripts hold the same arrays as the results dictionary."""
        wall = layered_wall()
        result = solve(wall, np.linspace(0, 10, 9), np.full(9, 20.0), 12.0, 600)
        for key in ("T", "T_L", "T_R", "q", "q_in", "q_out", "CXcR"):
            np.testing.assert_array_equal(getattr(wall, key), result[key])

    def test_lists_and_series_are_read_in_stored_order(self) -> None:
        """Every sequence type gives the results and the warning of the equivalent array."""
        values = [10.0, 10.0, -10.0]
        expected = None
        for boundary in (np.array(values), values, pd.Series(values, index=[2, 0, 1])):
            with self.subTest(type=type(boundary).__name__):
                wall = Construction([Layer(0.02, 0.01, 1.0, 1000, 2000)])
                with self.assertWarnsRegex(RuntimeWarning, "after 1 steps"):
                    result = solve(wall, boundary, boundary, 20.0, 3600)
                expected = result["T"] if expected is None else expected
                np.testing.assert_array_equal(result["T"], expected)

    def test_tdma_returns_double_precision(self) -> None:
        """One step from any number type returns a float64 array that later solves accept."""
        for dtype in (np.float32, np.longdouble):
            with self.subTest(dtype=dtype.__name__):
                start = np.full(27, 293.15, dtype=dtype)
                actual = layered_wall().TDMA(start, dtype(273.15), dtype(303.15), dtype(60))
                self.assertIs(actual.dtype.type, np.float64)

    def test_tdma_accepts_one_temperature_per_cell_and_side(self) -> None:
        """Single columns and one-element slices are read as such; any other count fails."""
        wall, start, left, right = layered_wall(), np.linspace(280, 300, 27), 273.15, 303.15
        expected = wall.TDMA(start, left, right, 60)
        self.assertEqual(expected.shape, (27,))
        np.testing.assert_array_equal(wall.TDMA(start[:, None], left, right, 60), expected)
        np.testing.assert_array_equal(wall.TDMA(start, np.array([left]), np.array([right]), 60), expected)
        for wrong in (293.15, start[:-1], np.tile(start, (27, 1))):
            with self.subTest(shape=np.shape(wrong)), self.assertRaises(ValueError):
                wall.TDMA(wrong, left, right, 60)
        with self.assertRaises(ValueError):
            wall.TDMA(start, np.full(3, left), np.full(3, right), 60)

    def test_first_row_holds_the_initial_temperature_and_no_flux(self) -> None:
        """The initial row keeps the given profile at the surfaces and zero heat flux."""
        wall, profile = layered_wall(), np.linspace(2, 18, 27)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = solve(wall, np.full(3, 0.0), np.full(3, 20.0), profile, 10)
        for key in ("T", "T_L", "T_R"):
            np.testing.assert_allclose(result[key][0], profile + KELVIN, rtol=0, atol=1e-12)
        for key in ("q", "q_in", "q_out"):
            np.testing.assert_array_equal(result[key][0], 0)

    def test_range_warning_covers_an_initial_profile(self) -> None:
        """Cells at 10, 0 and 20 degC between faces at 10 degC relax without a warning."""
        wall = Construction([Layer(0.03, 0.01, 1.0, 1000, 2000)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            solve(wall, np.full(9, 10.0), np.full(9, 10.0), np.array([10.0, 0.0, 20.0]), 300)

    def test_each_run_uses_the_current_wall_and_time_step(self) -> None:
        """Changing the air films, a resistance or dt between runs gives the result of a new wall."""

        def soften(wall: Construction) -> None:
            """Double the resistance of every cell and both neighbour links."""
            for name in ("R", "R_L", "R_R"):
                setattr(wall, name, 2 * getattr(wall, name))
            for name in ("K", "K_L", "K_R"):
                setattr(wall, name, getattr(wall, name) / 2)

        left, right = np.linspace(0, 10, 60), np.full(60, 20.0)
        changes = {
            "air films": (lambda wall: wall.boundary_layer(5.0, None), 600),
            "resistance": (soften, 600),
            "time step": (lambda wall: None, 60),
        }
        for name, (change, dt) in changes.items():
            with self.subTest(change=name):
                used, new = layered_wall(), layered_wall()
                before = solve(used, left, right, 12.0, 600)["CXcR"]
                change(used)
                change(new)
                after = solve(used, left, right, 12.0, dt)["CXcR"]
                np.testing.assert_array_equal(after, solve(new, left, right, 12.0, dt)["CXcR"])
                self.assertGreater(np.abs(after - before).max(), 1e-3)

    def test_one_cell_wall_follows_its_lumped_capacity(self) -> None:
        """A wall of one cell between unequal air films settles with its own time constant."""
        wall = Construction([Layer(0.01, 0.01, 1.0, 1000, 2000)])
        wall.boundary_layer(20.0, 5.0)
        result = solve(wall, np.zeros(1801), np.full(1801, 30.0), 10.0, 1.0)
        left, right = 1 / (1 / 20 + 0.005), 1 / (1 / 5 + 0.005)
        time_constant, steady = 0.01 * 2e6 / (left + right), 30 * right / (left + right)
        expected = steady + (10 - steady) * np.exp(-np.arange(1800) / time_constant)
        np.testing.assert_allclose(result["T"][:, 0] - KELVIN, expected, rtol=0, atol=1e-4)

    def test_temperatures_outside_the_physical_range_raise_a_warning(self) -> None:
        """A step change with hourly steps warns; steps within the stated limit stay in range."""

        def step_change(dt: float) -> np.ndarray:
            """Cool one face of a uniform slab and heat the other for a day; return degC."""
            points = int(DAY / dt) + 1
            wall = Construction([Layer(0.2, 0.01, 1.4, 880, 2400)])
            result = solve(wall, np.full(points, 5.0), np.full(points, 20.0), 12.5, dt)
            return result["T"] - KELVIN

        message = r"dt=3600 s.* span -0\.338 to 25\.338 °C, outside the 5\.000 to 20\.000 °C.*dt <= 100\.5"
        with self.assertWarnsRegex(RuntimeWarning, message):
            step_change(3600)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            temperature = step_change(100)
            self.assertGreaterEqual(temperature.min(), 5.0)
            self.assertLessEqual(temperature.max(), 20.0)

            hourly = 20 + 10 * np.sin(2 * np.pi * np.arange(49) / 24)
            smooth = Construction([Layer(0.2, 0.01, 1.4, 880, 2400)])
            solve(smooth, hourly, np.full(49, 20.0), 20.0, 3600)

    def test_later_boundary_values_do_not_excuse_an_earlier_overshoot(self) -> None:
        """The range at each time covers the initial and boundary temperatures up to that time."""
        for sign in (1.0, -1.0):
            boundary = sign * np.array([10.0, 10.0, -10.0])
            wall = Construction([Layer(0.02, 0.01, 1.0, 1000, 2000)])
            with self.subTest(sign=sign), self.assertWarnsRegex(RuntimeWarning, "after 1 steps"):
                solve(wall, boundary, boundary, sign * 20.0, 3600)

    def test_number_types_keep_a_wall_in_equilibrium(self) -> None:
        """Single- and extended-precision input leaves a wall at 20 degC between 20 degC boundaries."""
        for dtype in (np.float32, np.float64, np.longdouble):
            for properties, film in (([0.2, 0.01, 1.4, 880, 2400], 0.5), ([0.02, 0.01, 200, 900, 2700], 10.0)):
                with self.subTest(dtype=dtype.__name__, conductivity=properties[2]):
                    wall = Construction([Layer(*np.array(properties, dtype=dtype))])
                    wall.boundary_layer(film, film)
                    constant = np.full(3001, 20.0)
                    for method in ("crank-nicolson", "exact"):
                        with warnings.catch_warnings():
                            warnings.simplefilter("error")
                            result = solve(
                                wall, constant, constant, dtype(20), dtype(60), method=method
                            )
                        np.testing.assert_allclose(result["T"] - KELVIN, 20, rtol=0, atol=1e-9)
                        np.testing.assert_allclose(result["q_in"], 0, atol=1e-6)

    def test_number_types_keep_the_flux_through_a_thin_sheet(self) -> None:
        """A 20 um aluminium sheet between equal air films carries its analytical flux and exergy.

        The sheet starts at its steady temperature. Its resistance is less than a millionth of the
        total, so rounding it or a surface temperature would show in the flux and the exergy. The
        same values given as Python floats must return the same float64 arrays.
        """
        flux = -40 / (2 / 3 + 2e-5 / 200)
        exergy = KELVIN * flux**2 * (2e-5 / 200) / (20 + KELVIN) ** 2

        def sheet_result(values: list, number: type, method: str) -> dict:
            """Solve three steps between 0 and 40 degC air with every input of one number type."""
            wall = Construction([Layer(*values)])
            wall.boundary_layer(number(3), number(3))
            left, right = np.zeros(4, dtype=number), np.full(4, 40, dtype=number)
            return solve(wall, left, right, number(20), number(60), number(0), method)

        for dtype in (np.float32, np.float64, np.longdouble):
            values = np.array([2e-5, 2e-5, 200, 900, 2700], dtype=dtype)
            for method in ("crank-nicolson", "exact"):
                with self.subTest(dtype=dtype.__name__, method=method):
                    result = sheet_result(list(values), dtype, method)
                    np.testing.assert_allclose(result["q_in"][1:], flux, rtol=1e-6)
                    np.testing.assert_allclose(result["CXcR"][1:], exergy, rtol=1e-6)
                    expected = sheet_result([float(value) for value in values], float, method)
                    for key, value in result.items():
                        if isinstance(value, np.ndarray):
                            np.testing.assert_array_equal(value, expected[key])
                            self.assertIs(value.dtype.type, np.float64)

    def test_missing_input_stays_missing(self) -> None:
        """NaN and masked boundary values give NaN from their first step on and no step warning.

        A missing environment temperature only affects the exergy consumption of its two steps.
        """
        values = np.full(25, 20.0)
        values[12] = -999
        for missing in (np.where(values < 0, np.nan, values), np.ma.masked_less(values, 0)):
            wall = Construction([Layer(0.2, 0.01, 1.4, 880, 2400)])
            constant = np.full(25, 5.0)
            for method in ("crank-nicolson", "exact"):
                with self.subTest(type=type(missing).__name__, method=method), warnings.catch_warnings():
                    warnings.simplefilter("error")
                    rows = np.isnan(solve(wall, missing, constant, 12.5, 3600, method=method)["T"])
                    np.testing.assert_array_equal(rows.any(axis=1), np.arange(24) >= 12)
                    wall.solve_unsteady_exergy_conduction(missing, constant, constant, 5.0, 3600, method)
                    steps = np.isnan(wall.CXcR).all(axis=1)
                    np.testing.assert_array_equal(np.flatnonzero(steps), [11, 12])


class ExactTimeIntegrationTest(unittest.TestCase):
    """Check `method="exact"` against closed-form solutions and against itself with other steps."""

    def test_one_cell_follows_a_jump_and_a_ramp_exactly(self) -> None:
        """End and mean temperatures match the solution of one capacity behind two resistances.

        The boundaries jump to 0 degC and then warm by 6 K per hour, with steps from far below to
        far above the 50 s time constant.
        """
        time_constant, rate = 0.01 * 2e6 / (2 * 1.0 / 0.005), 6 / 3600

        def antiderivative(t: np.ndarray) -> np.ndarray:
            """Integrate the cell temperature [degC s] from 0 to t."""
            decay = time_constant * (1 - np.exp(-t / time_constant))
            return (10 + rate * time_constant) * decay + rate * (t**2 / 2 - time_constant * t)

        for dt in (0.01, 1.0, 60.0, 600.0, 86400.0):
            with self.subTest(dt=dt):
                time = np.arange(6) * dt
                wall = Construction([Layer(0.01, 0.01, 1.0, 1000, 2000)])
                result = solve(wall, rate * time, rate * time, 10.0, dt, method="exact")
                lag = time_constant * (1 - np.exp(-time / time_constant))
                expected = 10 * np.exp(-time / time_constant) + rate * (time - lag)
                atol = 1e-9
                np.testing.assert_allclose(
                    result["T"][:, 0] - KELVIN, expected[:-1], rtol=0, atol=atol
                )
                if dt >= 1:  # smaller steps lose digits in the closed-form difference below
                    mean = np.diff(antiderivative(time)) / dt
                    np.testing.assert_allclose(
                        result["T_half"][:, 0] - KELVIN, mean, rtol=0, atol=atol
                    )

    def test_step_coefficients_keep_full_precision_at_any_step_length(self) -> None:
        """One cell between equal resistances matches 60-digit arithmetic for any step length."""
        for x in (1e-9, 1e-6, 1e-3, 0.099, 0.101, 1.0, 30.0, 1000.0, 1e9):
            with self.subTest(x=x), localcontext(prec=60):
                decay = (-Decimal(x)).exp()
                phi1 = (1 - decay) / Decimal(x)
                phi2 = (1 - phi1) / Decimal(x)
                half = Decimal(1) / 2
                expected = [decay, phi1 - decay, 1 - phi1, phi1, half - phi1 + phi2, half - phi2]
                end, mean = time_steps.exact(np.full(2, 0.5), np.ones(1), x)
                actual = [matrix.sum() for m in (end, mean) for matrix in (m.P, m.S0, m.S1)]
                np.testing.assert_allclose(actual, [float(v) for v in expected], rtol=0, atol=1e-15)

    def test_step_change_matches_the_semi_infinite_solid(self) -> None:
        """Ten-minute steps follow the error-function solution that Crank-Nicolson overshoots."""
        conductivity, capacity, density, dt = 1.4, 880, 2400, 600
        diffusivity = conductivity / (capacity * density)
        hours, dx = 6, 0.005
        points = hours * 3600 // dt + 1
        wall = Construction([Layer(1.0, dx, conductivity, capacity, density)])
        surface, inside = np.full(points, 20.0), np.full(points, 5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = solve(wall, surface, inside, 5.0, dt, method="exact")
        temperature = result["T"] - KELVIN
        self.assertGreaterEqual(temperature.min(), 5 - 1e-9)
        self.assertLessEqual(temperature.max(), 20 + 1e-9)

        time = np.arange(points - 1) * dt
        position = (np.arange(wall.DN) + 0.5) * dx
        for n in (6, 12, 35):
            scale = 2 * math.sqrt(diffusivity * time[n])
            expected = 5 + 15 * np.array([math.erfc(x / scale) for x in position])
            self.assertLess(np.abs(temperature[n] - expected).max(), 0.02)
        absorbed = result["q_in_half"][:, 0].cumsum()[-1] * dt
        expected = 2 * conductivity * 15 * math.sqrt(hours * 3600 / (math.pi * diffusivity))
        self.assertLess(abs(absorbed / expected - 1), 0.002)

        with self.assertWarnsRegex(RuntimeWarning, "dt=600 s"):
            solve(wall, surface, inside, 5.0, dt)

    def test_results_do_not_depend_on_the_time_step(self) -> None:
        """Piecewise linear boundaries give the same temperatures and heat with 1 s and 1 h steps."""
        corners = 12 + np.random.default_rng(3).normal(0, 8, (2, 7))
        coarse_time = np.arange(7) * 3600
        coarse = solve(layered_wall(), *corners, 15.0, 3600, method="exact")
        for dt in (1, 100):
            with self.subTest(dt=dt):
                time = np.arange(6 * 3600 // dt + 1) * dt
                sides = [np.interp(time, coarse_time, corner) for corner in corners]
                fine = solve(layered_wall(), *sides, 15.0, dt, method="exact")
                steps = 3600 // dt
                np.testing.assert_allclose(fine["T"][::steps], coarse["T"], rtol=0, atol=1e-8)
                for key in ("T_half", "q_in_half", "q_out_half"):
                    mean = fine[key].reshape(6, steps, -1).mean(axis=1)
                    np.testing.assert_allclose(mean, coarse[key], rtol=0, atol=1e-6)

    def test_layers_with_extreme_contrast_reach_the_steady_state(self) -> None:
        """Copper sheet, insulation and concrete settle on the temperatures of their resistances."""
        layers = [
            Layer(0.002, 0.001, 400, 385, 8900),
            Layer(0.10, 0.01, 0.02, 1400, 30),
            Layer(0.20, 0.01, 1.4, 880, 2200),
        ]
        wall = Construction(layers)
        wall.boundary_layer(8.0, 25.0)
        resistance = 1 / 8 + 0.002 / 400 + 0.10 / 0.02 + 0.20 / 1.4 + 1 / 25
        flux = 20 / resistance
        before_node = 1 / 8 + np.cumsum(wall.R) - wall.R / 2
        for dt, points in ((60, 40000), (1e7, 4)):
            with self.subTest(dt=dt):
                ones = np.ones(points)
                result = solve(wall, 20 * ones, 0 * ones, 5.0, dt, method="exact")
                np.testing.assert_allclose(
                    result["T"][-1] - KELVIN, 20 - flux * before_node, rtol=0, atol=1e-6
                )
                np.testing.assert_allclose(result["q_half"][-1], flux, rtol=1e-6)

    def test_metal_foil_at_a_fixed_surface_takes_up_its_heat(self) -> None:
        """In the first second, 0.4 um of copper warms by 20 K while insulation draws 8 W/m2.

        The copper settles within a microsecond, but the heat it stores still has to pass its faces.
        """
        copper, insulation = Layer(4e-7, 2e-7, 400, 385, 8900), Layer(0.1, 0.1, 0.02, 1400, 30)
        wall = Construction([copper, insulation, Layer(2.0, 2.0, 1.4, 880, 2200)])
        ones = np.ones(3)
        result = solve(wall, 20 * ones, 0 * ones, 0.0, 1, method="exact")
        cell_heat, drawn = 2e-7 * 385 * 8900 * 20, 20 / (0.05 / 0.02)
        np.testing.assert_allclose(
            result["q_in_half"][0, :3], [2 * cell_heat + drawn, cell_heat + drawn, drawn], rtol=0, atol=2e-3
        )
        stored = wall.dx * wall.C * np.diff(result["T"], axis=0)
        np.testing.assert_allclose((result["q_in_half"] - result["q_out_half"])[0], stored[0], rtol=0, atol=2e-3)

    def test_metal_foil_between_insulation_keeps_equilibrium_and_the_steady_flux(self) -> None:
        """Copper cells of 0.2 um, over 10**16 times faster than the wall, do not disturb the rest.

        The wall stays at 20 degC between 20 degC air, carries the flux of its resistances after one
        very long step, and follows a random boundary like a wall whose foil is a single cell.
        """
        def wall(foil_cell: float) -> Construction:
            """Return the wall with a 20 um foil in cells of the given size [m]."""
            insulation = Layer(0.10, 0.01, 0.02, 1400, 30)
            foil, concrete = Layer(2e-5, foil_cell, 400, 385, 8900), Layer(2.0, 0.1, 1.4, 880, 2200)
            result = Construction([insulation, foil, insulation, concrete])
            result.boundary_layer(8.0, 25.0)
            return result

        fine, ones = wall(2e-7), np.ones(25)
        still = solve(fine, 20 * ones, 20 * ones, 20.0, 3600, method="exact")
        for key in ("T", "T_half"):
            np.testing.assert_allclose(still[key] - KELVIN, 20, rtol=0, atol=1e-10)
        np.testing.assert_allclose(still["q_half"], 0, atol=1e-3)

        flux = 20 / (1 / 8 + 0.20 / 0.02 + 2e-5 / 400 + 2.0 / 1.4 + 1 / 25)
        steady = solve(fine, 20 * ones[:3], 0 * ones[:3], 5.0, 1e10, method="exact")
        np.testing.assert_allclose(steady["q_half"][-1], flux, rtol=0, atol=1e-3)

        sides = 12 + np.random.default_rng(8).normal(0, 6, (2, 50))
        split = solve(fine, *sides, 15.0, 3600, method="exact")["T"]
        whole = solve(wall(2e-5), *sides, 15.0, 3600, method="exact")["T"]
        outside = np.r_[0:10, 110:140]
        np.testing.assert_allclose(split[:, outside], np.delete(whole, 10, axis=1), rtol=0, atol=1e-6)

    def test_first_row_holds_the_flux_of_the_initial_jump(self) -> None:
        """The first row follows from the initial temperature and the first boundary temperature."""
        left, right = np.full(3, 20.0), np.full(3, 10.0)
        exact = solve(layered_wall(), left, right, 5.0, 60, method="exact")
        into_left, out_right = 15 / (1 / 25 + 0.005 / 0.7), -5 / (1 / 8 + 0.005 / 1.4)
        self.assertAlmostEqual(exact["q_in"][0, 0], into_left, places=6)
        self.assertAlmostEqual(exact["T_L"][0, 0] - KELVIN, 20 - into_left / 25, places=9)
        self.assertAlmostEqual(exact["q_out"][0, -1], out_right, places=6)
        self.assertAlmostEqual(exact["T_R"][0, -1] - KELVIN, 10 + out_right / 8, places=9)

    def test_mean_surface_temperatures_follow_from_the_mean_fluxes(self) -> None:
        """Step averages obey the same half-cell and air-film resistances as instantaneous values."""
        wall = layered_wall()
        left, right = 15 + np.random.default_rng(11).normal(0, 3, (2, 50)).cumsum(axis=1)
        result = solve(wall, left, right, 12.0, 600, method="exact")
        into, out = result["q_in_half"] * wall.R / 2, result["q_out_half"] * wall.R / 2
        close = {"rtol": 0, "atol": 1e-9}
        np.testing.assert_allclose(result["T_L_half"] - result["T_half"], into, **close)
        np.testing.assert_allclose(result["T_half"] - result["T_R_half"], out, **close)
        air = (left[:-1] + left[1:]) / 2 + KELVIN
        np.testing.assert_allclose(air - result["T_L_half"][:, 0], result["q_in_half"][:, 0] / 25, **close)

    def test_method_names(self) -> None:
        """Crank-Nicolson stays the default, results name their method, and other names fail."""
        wall, boundary = layered_wall(), np.linspace(0, 10, 5)
        named = solve(wall, boundary, boundary, 5.0, 60)["T"]
        wall.solve_unsteady_exergy_conduction(boundary, boundary, boundary, 5.0, 60)
        self.assertEqual(wall.results["unsteady"]["method"], "crank-nicolson")
        np.testing.assert_array_equal(wall.results["unsteady"]["T"], named)
        exact = solve(wall, boundary, boundary, 5.0, 60, method="exact")
        self.assertEqual(exact["method"], "exact")
        self.assertGreater(np.abs(exact["T"] - named).max(), 1e-3)
        with self.assertRaisesRegex(ValueError, "Crank"):
            solve(wall, boundary, boundary, 5.0, 60, method="Crank")


class PeriodicConductionTest(unittest.TestCase):
    """Check the repeating state against marching, closed forms and balances over one period."""

    def periodic(
        self, wall: Construction, left: np.ndarray, right: np.ndarray, dt: float, method: str, environment=10.0
    ) -> dict:
        """Solve one period with a constant or given environment temperature and return the results."""
        wall.solve_periodic_exergy_conduction(np.full(len(left), environment), left, right, dt, method)
        return wall.results["periodic"]

    def random_day(self, seed: int, points: int) -> np.ndarray:
        """Return random left and right temperatures [degC] whose first and last values are equal."""
        values = 12 + np.random.default_rng(seed).normal(0, 6, (2, points))
        return np.hstack((values, values[:, :1]))

    def test_one_period_equals_the_last_day_of_a_long_run(self) -> None:
        """Every result matches the fortieth repetition of a random day of even or odd length."""
        dt = 1800
        for steps, method in itertools.product((48, 47), ("crank-nicolson", "exact")):
            day = np.vstack((self.random_day(5, steps), self.random_day(6, steps)[0]))
            *repeated, environment = np.hstack([day[:, :-1]] * 40 + [day[:, :1]])
            with self.subTest(steps=steps, method=method), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                marched = solve(layered_wall(), *repeated, 30.0, dt, environment, method)
                result = self.periodic(layered_wall(), *day[:2], dt, method, day[2])
                self.assertEqual(set(result), set(marched))
                for key, value in marched.items():
                    if isinstance(value, np.ndarray):
                        self.assertEqual(len(result[key]), steps)
                        np.testing.assert_allclose(
                            result[key], value[-steps:], rtol=0, atol=1e-8, err_msg=key
                        )

    def test_metal_sheet_between_equal_faces_carries_no_heat_across_its_centre(self) -> None:
        """Faces that rest at 0 or 20 degC for half a year each leave no flux behind."""
        for steps, method in itertools.product((52560, 52559), ("crank-nicolson", "exact")):
            with self.subTest(steps=steps, method=method):
                faces = np.zeros(steps + 1)
                faces[10:26290] = 20
                sheet = Construction([Layer(4e-6, 1e-6, 400, 385, 8960)])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    result = self.periodic(sheet, faces, faces, 600, method)
                np.testing.assert_allclose(result["q_out"][:, 1], 0, atol=1e-3)

    def test_foil_in_the_middle_of_a_symmetric_wall_carries_no_heat(self) -> None:
        """No heat crosses the centre of 0.4 um copper between equal layers and equal faces."""
        slab, insulation = Layer(0.2, 0.05, 1.4, 880, 2400), Layer(0.06, 0.03, 0.04, 1030, 30)
        foil, faces = Layer(4e-7, 2e-7, 400, 385, 8960), np.array([0.0, 40.0, 0.0])
        for method, atol in (("crank-nicolson", 1e-3), ("exact", 0.01)):
            with self.subTest(method=method):
                wall = Construction([slab, insulation, foil, insulation, slab])
                result = self.periodic(wall, faces, faces, 600, method)
                np.testing.assert_allclose(result["q_out"][:, 6], 0, atol=atol)

    def test_two_short_steps_keep_the_steady_mean_of_a_slow_wall(self) -> None:
        """A period of 20 ns on a wall that takes weeks to settle has the flux of its mean temperatures."""
        layers = [Layer(4e-6, 1e-6, 400, 385, 8960), Layer(0.1, 0.01, 0.02, 1400, 30), Layer(2, 0.1, 1.4, 880, 2200)]
        flux = (10 - 100) / (1 / 8 + 4e-6 / 400 + 0.1 / 0.02 + 2 / 1.4 + 1 / 25)
        for method in ("crank-nicolson", "exact"):
            with self.subTest(method=method):
                wall = Construction(layers)
                wall.boundary_layer(8, 25)
                result = self.periodic(wall, np.array([0.0, 20.0, 0.0]), np.full(3, 100.0), 1e-8, method)
                sides = [result[key][:, cell].mean() for key, cell in (("q_in_half", 0), ("q_out_half", -1))]
                np.testing.assert_allclose(sides, flux, rtol=0, atol=1e-3)

    def test_shortest_periods(self) -> None:
        """Two long steps on copper follow the faces, and a single step gives the steady state."""
        faces = np.array([0.0, 20.0, 0.0])
        for method, expected in (("crank-nicolson", [10, 10]), ("exact", [0, 20])):
            with self.subTest(method=method):
                foil = Construction([Layer(1e-7, 1e-7, 400, 385, 8960)])
                result = self.periodic(foil, faces, faces, 604800, method)
                np.testing.assert_allclose(result["T"][:, 0] - KELVIN, expected, rtol=0, atol=1e-9)
                wall = layered_wall()
                result = self.periodic(wall, np.zeros(2), np.full(2, 20.0), 60, method)
                before_node = 1 / 25 + np.cumsum(wall.R) - wall.R / 2
                steady = 20 * before_node / (1 / 25 + wall.R_tot + 1 / 8)
                np.testing.assert_allclose(result["T"][0] - KELVIN, steady, rtol=0, atol=1e-9)

    def test_metal_sheet_in_equilibrium_carries_no_heat(self) -> None:
        """Crank-Nicolson barely damps a 1 um copper cell, but round-off does not add up to a flux."""
        for steps, method in itertools.product((24, 23, 20000, 19999), ("crank-nicolson", "exact")):
            with self.subTest(steps=steps, method=method):
                sheet, warm = Construction([Layer(4e-6, 1e-6, 400, 385, 8960)]), np.full(steps + 1, 20.0)
                result = self.periodic(sheet, warm, warm, 600, method)
                for key in ("q", "q_in", "q_out", "q_half"):
                    np.testing.assert_allclose(result[key], 0, atol=1e-3, err_msg=key)

    def test_metal_sheet_follows_its_faces_for_a_day_and_a_year(self) -> None:
        """Both faces of 4 um copper swing by 10 K a day, and each half takes up its own heat.

        The sheet settles within microseconds, so no heat crosses its centre and the faces pass the
        heat that warms half of it.
        """
        half_capacity = 2e-6 * 385 * 8960
        for days, method in itertools.product((1, 366), ("crank-nicolson", "exact")):
            with self.subTest(days=days, method=method):
                faces = 20 + 10 * np.sin(2 * np.pi * np.arange(days * 144 + 1) / 144)
                faces[-1] = faces[0]
                sheet = Construction([Layer(4e-6, 1e-6, 400, 385, 8960)])
                result = self.periodic(sheet, faces, faces, 600, method)
                np.testing.assert_allclose(result["q_out"][:, 1], 0, atol=1e-3)
                np.testing.assert_allclose(
                    result["q_in_half"][:, 0], half_capacity * np.diff(faces) / 600, rtol=0, atol=1e-3
                )

    def test_daily_sine_matches_the_analytical_harmonic_solution(self) -> None:
        """Both methods reproduce the exact slab solution from the first row on."""
        slab, dt = HarmonicSlab(), 600
        left = slab.left_face(np.arange(DAY // dt + 1) * dt)
        for method in ("crank-nicolson", "exact"):
            with self.subTest(method=method):
                result = self.periodic(slab.wall(), left, np.full(len(left), 20.0), dt, method)
                temperature_error, flux_error, exergy_error = slab.errors(result, slice(None), dt)
                self.assertLess(temperature_error, 0.02)
                self.assertLess(flux_error, 0.01)
                self.assertLess(exergy_error, 0.01)

    def test_wall_too_slow_to_march_keeps_its_steady_mean(self) -> None:
        """Hourly cycles on a wall that takes months to settle average to the steady profile.

        Conduction is linear, so the time average of each cell is the steady temperature between
        the average boundary temperatures.
        """
        layers = [Layer(1.0, 0.05, 1.4, 880, 2400), Layer(0.5, 0.05, 0.03, 1030, 30), Layer(1.0, 0.05, 1.4, 880, 2400)]
        hour, dt = self.random_day(9, 12), 300
        left, right = hour[:, :-1].mean(axis=1)
        for method in ("crank-nicolson", "exact"):
            with self.subTest(method=method), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                wall = Construction(layers)
                wall.boundary_layer(25.0, 8.0)
                result = self.periodic(wall, *hour, dt, method)
                before_node = 1 / 25 + np.cumsum(wall.R) - wall.R / 2
                steady = left + (right - left) * before_node / (1 / 25 + wall.R_tot + 1 / 8)
                np.testing.assert_allclose(
                    result["T_half"].mean(axis=0) - KELVIN, steady, rtol=0, atol=1e-7
                )

    def test_each_cell_returns_all_heat_over_a_period(self) -> None:
        """Every step balances, the first one included, and a period stores nothing."""
        rng = np.random.default_rng(12)
        for case in range(12):
            layers = [
                Layer(0.01 * cells, 0.01, *rng.uniform([0.03, 700, 20], [3, 1500, 2500]))
                for cells in rng.integers(1, 7, rng.integers(1, 4))
            ]
            wall = Construction(layers)
            wall.boundary_layer(*(None if rng.random() < 0.3 else rng.uniform(2, 40) for _ in range(2)))
            dt, method = float(rng.choice([60, 3600])), ("crank-nicolson", "exact")[case % 2]
            with self.subTest(case=case, method=method, dt=dt), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = self.periodic(wall, *self.random_day(case, 24), dt, method)
                following = np.roll(result["T"], -1, axis=0)
                stored = wall.C * wall.dx * (following - result["T"]) / dt
                net = result["q_in_half"] - result["q_out_half"]
                scale = np.abs(result["q_in_half"]).max()
                np.testing.assert_allclose(net / scale, stored / scale, rtol=0, atol=1e-9)
                np.testing.assert_allclose(net.mean(axis=0) / scale, 0, atol=1e-9)

    def test_input_that_is_not_one_closed_period_is_rejected(self) -> None:
        """Open periods name the array and the remedy; unequal lengths and one value also fail."""
        closed, opened = np.array([10.0, 14.0, 10.0]), np.array([10.0, 14.0, 12.0])
        for position, name in enumerate(("T0", "Left_BC", "Right_BC")):
            arrays = [closed] * 3
            arrays[position] = opened
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, rf"^{name} .*np\.append\({name}, {name}\[0\]\)"):
                    layered_wall().solve_periodic_exergy_conduction(*arrays, 60)
                arrays[position] = closed[:1]
                with self.assertRaisesRegex(ValueError, "same length"):
                    layered_wall().solve_periodic_exergy_conduction(*arrays, 60)
        with self.assertRaisesRegex(ValueError, "at least two"):
            layered_wall().solve_periodic_exergy_conduction(closed[:1], closed[:1], closed[:1], 60)
        with self.assertRaisesRegex(ValueError, "crank-nicolson"):
            layered_wall().solve_periodic_exergy_conduction(closed, closed, closed, 60, "euler")

    def test_round_off_between_the_ends_of_a_period_is_ignored(self) -> None:
        """Ends that differ by 0.9 uK give the closed period, even through a copper sheet."""
        closed = np.array([10.0, 14.0, 12.0, 10.0])
        nearly = closed + np.array([0, 0, 0, 9e-7])
        given = nearly.copy()
        sheet = Construction([Layer(0.001, 0.001, 400, 385, 8960)])
        for method in ("crank-nicolson", "exact"):
            with self.subTest(method=method):
                expected = self.periodic(sheet, closed, closed, 3600, method, closed)
                result = self.periodic(sheet, nearly, nearly, 3600, method, nearly)
                for key in ("T", "T_half", "T0_half", "q_in", "q_in_half"):
                    np.testing.assert_array_equal(result[key], expected[key], err_msg=key)
        np.testing.assert_array_equal(nearly, given)
        self.periodic(sheet, np.array([0.28, 0.280001]), np.array([20.0, 20.0]), 3600, "exact")
        with self.assertRaisesRegex(ValueError, "Left_BC must hold one period"):
            self.periodic(sheet, closed + np.array([0, 0, 0, 2e-6]), closed, 3600, "exact")

    def test_invalid_input_leaves_earlier_results_alone(self) -> None:
        """Missing values, two-dimensional arrays and an impossible time step raise a clear error."""
        day = np.array([10.0, 14.0, 12.0, 10.0])
        wall = layered_wall()
        before = self.periodic(wall, day, day, 3600, "exact")
        missing = np.array([10.0, np.nan, 12.0, 10.0])
        cases = [
            (position, missing, f"{name} must not contain")
            for position, name in enumerate(("T0", "Left_BC", "Right_BC"))
        ]
        cases += [(1, np.tile(day[:, None], 2), "one-dimensional")]
        cases += [
            (3, dt, "dt must be a positive number") for dt in (0, -60, np.nan, np.inf, np.array([60.0]))
        ]
        longer = np.append(day, day)
        for position, value, message in cases:
            for method in ("crank-nicolson", "exact"):
                arguments = [day, day, day, 3600, method] if position < 3 else [longer, longer, longer, 3600, method]
                arguments[position] = value
                with self.subTest(message=message, value=value, method=method):
                    with self.assertRaisesRegex(ValueError, message):
                        wall.solve_periodic_exergy_conduction(*arguments)
        self.assertIs(wall.results["periodic"], before)
        self.assertEqual(wall.tN, 4)

    def test_large_steps_warn_only_with_crank_nicolson(self) -> None:
        """Switching between 0 and 20 degC every 12 hours overshoots with hourly Crank-Nicolson steps."""
        switched = np.repeat([0.0, 20.0, 0.0], [12, 12, 1])
        wall = HarmonicSlab().wall()
        message = r"outside the 0\.000 to 20\.000 °C range of the boundary"
        with self.assertWarnsRegex(RuntimeWarning, message) as caught:
            wall.solve_periodic_exergy_conduction(switched, switched, switched, 3600)
        self.assertEqual(caught.filename, __file__)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = self.periodic(wall, switched, switched, 3600, "exact")
        self.assertGreaterEqual(result["T"].min() - KELVIN, -1e-9)
        self.assertLessEqual(result["T"].max() - KELVIN, 20 + 1e-9)

    def test_default_method_is_that_of_the_unsteady_solver(self) -> None:
        """Without a method name the periodic solver uses Crank-Nicolson as well."""
        wall, boundary = layered_wall(), np.array([10.0, 14.0, 10.0])
        wall.solve_periodic_exergy_conduction(boundary, boundary, boundary, 60)
        self.assertEqual(wall.results["periodic"]["method"], "crank-nicolson")

    def test_unsteady_results_are_kept(self) -> None:
        """A periodic run adds its own results and leaves those of an earlier unsteady run."""
        wall, boundary = layered_wall(), np.array([10.0, 14.0, 10.0])
        unsteady = solve(wall, boundary, boundary, 5.0, 60)
        periodic = self.periodic(wall, boundary, boundary, 60, "exact")
        self.assertIs(wall.get_results("unsteady"), unsteady)
        self.assertIs(wall.get_results("periodic"), periodic)
        self.assertEqual((periodic["simulation_type"], periodic["method"]), ("periodic", "exact"))
        np.testing.assert_array_equal(wall.CXcR, periodic["CXcR"])


class ExergyTest(unittest.TestCase):
    """Compare exergy consumption with the Gouy-Stodola relation for steady conduction."""

    def test_steady_exergy_matches_entropy_generation(self) -> None:
        """Both solvers give T0 q (1/T_cold - 1/T_hot) between the wall faces.

        The heat flux comes from the series resistance of the layers and both air films.
        """
        resistance = 1 / 25 + 0.02 / 0.7 + 0.10 / 0.04 + 0.15 / 1.4 + 1 / 8
        left, right, environment = 0.0, 22.0, 12.0
        flux = (left - right) / resistance
        left_face = left + KELVIN - flux / 25
        right_face = right + KELVIN + flux / 8
        expected = (environment + KELVIN) * flux * (1 / right_face - 1 / left_face)

        wall = layered_wall()
        ones = np.ones(2000)
        for method in ("crank-nicolson", "exact"):
            unsteady = solve(wall, left * ones, right * ones, 10.0, 600, environment, method)
            np.testing.assert_allclose(unsteady["CXcR"][-1].sum(), expected, rtol=1e-4)

        wall.solve_pseudo_unsteady_exergy_conduction(
            np.array([environment, environment + 10]), np.full(2, left), np.full(2, right)
        )
        pseudo = wall.results["pseudo_unsteady"]["CXcR"].sum(axis=1)
        scaled = expected * np.array([1, (environment + 10 + KELVIN) / (environment + KELVIN)])
        np.testing.assert_allclose(pseudo, scaled, rtol=1e-10)
        print(f"Steady layered wall: exergy consumption {expected:.6f} W/m2", flush=True)


class ExergyBalanceTest(unittest.TestCase):
    """The entries around CXcR account for the exergy that enters, leaves, stays and is consumed."""

    @staticmethod
    def daily_cycle(refinement: int, method: str = "crank-nicolson") -> dict:
        """Return a mild day on an insulated wall whose layers differ in cell size.

        The factor divides the cell sizes and the time step.
        """
        dt = 1200 // refinement
        phase = 2 * np.pi * np.arange(DAY // dt + 1) * dt / DAY
        wall = Construction(
            [Layer(0.1, 0.025 / refinement, 0.04, 1030, 30), Layer(0.2, 0.02 / refinement, 1.4, 880, 2400)]
        )
        wall.boundary_layer(25.0, 8.0)
        wall.solve_periodic_exergy_conduction(
            5 + 3 * np.cos(phase), 2 + 6 * np.sin(phase), 20 + np.sin(phase), dt, method
        )
        return wall.results["periodic"]

    def test_steady_flows_and_films_follow_the_resistances(self) -> None:
        """Exergy through each boundary and consumed by each film matches q (1 - T0/T) by hand."""
        wall = Construction([Layer(0.2, 0.01, 1.4, 880, 2400)])
        wall.boundary_layer(25.0, 8.0)
        flux = -20 / (1 / 25 + 0.2 / 1.4 + 1 / 8)
        cold, hot, environment = 0 + KELVIN, 20 + KELVIN, 10 + KELVIN
        cold_face, hot_face = cold - flux / 25, hot + flux / 8
        expected = {
            "X_in": flux * (1 - environment / cold),
            "X_out": flux * (1 - environment / hot),
            "CXcR_film_left": environment * flux * (1 / cold_face - 1 / cold),
            "CXcR_film_right": environment * flux * (1 / hot - 1 / hot_face),
        }
        ones = np.ones(4)
        wall.solve_pseudo_unsteady_exergy_conduction(10 * ones, 0 * ones, 20 * ones)
        wall.solve_periodic_exergy_conduction(10 * ones, 0 * ones, 20 * ones, 3600)
        for kind, rows, residual in (("pseudo_unsteady", 4, 1e-12), ("periodic", 3, 1e-5)):
            with self.subTest(kind=kind):
                result = wall.results[kind]
                for key, value in expected.items():
                    np.testing.assert_allclose(result[key], np.full(rows, value), rtol=1e-9)
                self.assertEqual(result["X_stored"].shape, (rows, wall.DN))
                np.testing.assert_allclose(result["X_stored"], 0, atol=1e-9)
                self.assertEqual(result["X_residual"].shape, (rows,))
                np.testing.assert_allclose(result["X_residual"], 0, atol=residual)
                film = result["CXcR_film_left"] + result["CXcR_film_right"]
                self.assertAlmostEqual((film / (film + result["CXcR"].sum(axis=1)))[0], 0.527, places=3)

    def test_every_row_of_a_quasi_steady_run_uses_its_own_environment(self) -> None:
        """Column-shaped and single-precision input gives the flows and films found by hand."""
        environment, left, right = np.array([[10.0, -5.0, 31.0], [0.0, 4.0, 30.0], [20.0, 21.0, 24.0]])
        wall = Construction([Layer(0.2, 0.01, 1.4, 880, 2400)])
        wall.boundary_layer(25.0, 8.0)
        flux = (left - right) / (1 / 25 + 0.2 / 1.4 + 1 / 8)
        T0, cold, hot = environment + KELVIN, left + KELVIN, right + KELVIN
        expected = {
            "X_in": flux * (1 - T0 / cold),
            "X_out": flux * (1 - T0 / hot),
            "CXcR_film_left": T0 * flux * (1 / (cold - flux / 25) - 1 / cold),
            "CXcR_film_right": T0 * flux * (1 / hot - 1 / (hot + flux / 8)),
        }
        for number in (np.float64, np.float32):
            for shape in ((3,), (3, 1)):
                with self.subTest(number=number.__name__, shape=shape):
                    wall.solve_pseudo_unsteady_exergy_conduction(
                        environment.astype(number).reshape(shape), left.astype(number), right.astype(number)
                    )
                    result = wall.results["pseudo_unsteady"]
                    for key, value in expected.items():
                        np.testing.assert_allclose(result[key], value, rtol=1e-10, err_msg=key)
                    np.testing.assert_allclose(result["X_residual"], np.zeros(3), rtol=0, atol=1e-11)

    def test_quasi_steady_input_is_read_like_a_double_precision_array(self) -> None:
        """Lists, Series and other number types give the float64 results, and a masked value gives NaN."""
        values = [[10.0, -5.0, 31.0], [0.0, 4.0, 30.0], [20.0, 21.0, 24.0]]
        wall = Construction([Layer(0.2, 0.01, 1.4, 880, 2400)])
        wall.boundary_layer(25.0, 8.0)

        def run(convert) -> dict[str, np.ndarray]:
            """Return the results for the input in another form."""
            wall.solve_pseudo_unsteady_exergy_conduction(*map(convert, values))
            return wall.results["pseudo_unsteady"]

        expected = run(np.array)
        forms = {
            "list": list,
            "Series": lambda row: pd.Series(row, index=[2, 0, 1]),
            "float32": np.float32,
            "longdouble": np.longdouble,
        }
        for name, convert in forms.items():
            with self.subTest(form=name):
                result = run(convert)
                self.assertEqual(result.keys(), expected.keys())
                for key, value in expected.items():
                    self.assertEqual(np.asarray(result[key]).dtype, np.asarray(value).dtype, key)
                    np.testing.assert_array_equal(result[key], value, err_msg=key)

        for masked in range(3):
            with self.subTest(masked=("T0", "Left_BC", "Right_BC")[masked]):
                rows = [np.ma.masked_array(row, [False, i == masked, False]) for i, row in enumerate(values)]
                wall.solve_pseudo_unsteady_exergy_conduction(*rows)
                result = wall.results["pseudo_unsteady"]
                np.testing.assert_array_equal(np.isnan(result["CXcR"]).all(axis=1), [False, True, False])
                self.assertFalse(np.isnan(result["CXcR"][[0, 2]]).any())
                self.assertNotIsInstance(result["X_in"], np.ma.MaskedArray)

    def test_fixed_surface_temperatures_have_no_film(self) -> None:
        """Without convection coefficients the films consume nothing."""
        wall = Construction([Layer(0.2, 0.01, 1.4, 880, 2400)])
        result = solve(wall, np.zeros(5), np.full(5, 20.0), 5.0, 60)
        for key in ("CXcR_film_left", "CXcR_film_right"):
            np.testing.assert_array_equal(result[key], np.zeros(4))

    def test_residual_falls_with_the_square_of_grid_and_step(self) -> None:
        """The balance closes to second order while all temperatures and the environment vary."""
        for method in ("crank-nicolson", "exact"):
            with self.subTest(method=method):
                coarse, fine = (self.daily_cycle(refinement, method) for refinement in (1, 2))
                consumed = fine["CXcR"].sum(axis=1).mean()
                self.assertLess(np.abs(fine["X_residual"]).max(), 1e-3 * consumed)
                ratio = np.abs(coarse["X_residual"]).mean() / np.abs(fine["X_residual"]).mean()
                self.assertAlmostEqual(ratio, 4, delta=0.3)

    def test_residual_is_what_the_other_entries_leave_open(self) -> None:
        """The entries add up to the inflow in every row."""
        result = self.daily_cycle(1)
        others = [result[key] for key in ("X_out", "CXcR_film_left", "CXcR_film_right", "X_residual")]
        others += [result["X_stored"].sum(axis=1), result["CXcR"].sum(axis=1)]
        np.testing.assert_allclose(sum(others), result["X_in"], rtol=0, atol=1e-12)

    def test_storage_adds_up_to_the_exergy_content(self) -> None:
        """With a constant environment, storage over a run is the change of the content of each cell."""
        wall = layered_wall()
        sides = 12 + np.random.default_rng(6).normal(0, 6, (2, 60))
        result = solve(wall, *sides, 25.0, 300, method="exact")
        environment = 10 + KELVIN
        content = wall.dx * wall.C * (
            result["T"] - environment - environment * np.log(result["T"] / environment)
        )
        stored = result["X_stored"][:-1].sum(axis=0) * 300
        np.testing.assert_allclose(stored, content[-1] - content[0], rtol=1e-8)

    def test_storage_keeps_its_precision_in_very_short_steps(self) -> None:
        """A temperature change of a microkelvin stores the exergy of a 40-digit calculation."""
        wall = Construction([Layer(0.2, 0.2, 1.4, 880, 2400)])
        wall.boundary_layer(25.0, 8.0)
        result = solve(wall, np.zeros(3), np.full(3, 20.0), 10.0, 0.01, method="exact")
        with localcontext() as context:
            context.prec = 40
            start, end = (Decimal(float(value)) for value in result["T"][:, 0])
            exergy = end - start - Decimal(10 + KELVIN) * (end / start).ln()
            expected = float(exergy * Decimal(0.2 * 880 * 2400 / 0.01))
        self.assertGreater(expected, 0)
        np.testing.assert_allclose(result["X_stored"][0, 0], expected, rtol=1e-4)

    def test_first_default_step_shows_its_missing_consumption(self) -> None:
        """A wall already in steady state has steady flows, but CXcR starts from half the flux."""
        wall = layered_wall()
        ones = np.ones(4)
        wall.solve_pseudo_unsteady_exergy_conduction(10 * ones, 0 * ones, 20 * ones)
        steady = wall.results["pseudo_unsteady"]
        wall.solve_unsteady_exergy_conduction(
            10 * ones, 0 * ones, 20 * ones, steady["T"][0] - KELVIN, 60
        )
        result = wall.results["unsteady"]
        for key in ("X_in", "X_out", "CXcR_film_left", "CXcR_film_right"):
            np.testing.assert_allclose(result[key], steady[key][:3], rtol=1e-8)
        consumed = steady["CXcR"][0].sum()
        np.testing.assert_allclose(result["X_residual"], [0.75 * consumed, 0, 0], atol=1e-4 * consumed)


class SummaryTest(unittest.TestCase):
    """Read the printed summary the way a user does."""

    def summary(self, wall: Construction, kind: str) -> str:
        """Return the text printed for one simulation type."""
        with redirect_stdout(StringIO()) as text:
            wall.print_simulation_summary(kind)
        return text.getvalue()

    def test_total_exergy_is_a_time_integral(self) -> None:
        """The printed total for one day does not depend on the time step."""
        totals = {}
        for dt in (60, 600):
            time = np.arange(DAY // dt + 1) * dt
            wall = layered_wall()
            left = 15 + 5 * np.sin(2 * np.pi * time / DAY)
            solve(wall, left, np.full(len(time), 15.0), 15.0, dt)
            text = self.summary(wall, "unsteady")
            self.assertIn(f"Time interval: {dt} seconds", text)
            self.assertIn("Total simulation time: 24.0 hours", text)
            self.assertIn("Time integration: crank-nicolson", text)
            match = re.search(r"Total wall exergy consumption: ([\d.]+) kJ/m²", text)
            self.assertIsNotNone(match, text)
            totals[dt] = float(match[1])
            integral = wall.results["unsteady"]["CXcR"].sum() * dt / 1000
            self.assertAlmostEqual(totals[dt], integral, places=5)
        self.assertAlmostEqual(totals[600] / totals[60], 1, delta=0.01)

    def test_summary_names_the_method_and_averages_the_flux_over_time(self) -> None:
        """Flux and exergy of one long exact step follow from time averages, not initial values."""
        wall = Construction([Layer(0.01, 0.01, 1.0, 1000, 2000)])
        wall.boundary_layer(20.0, 5.0)
        solve(wall, np.zeros(2), np.full(2, 30.0), 20.0, 3600, method="exact")
        left, right = 1 / (1 / 20 + 0.005), 1 / (1 / 5 + 0.005)
        steady, time_constant = 30 * right / (left + right), 0.01 * 2e6 / (left + right)
        mean = steady + (20 - steady) * time_constant / 3600 * (1 - np.exp(-3600 / time_constant))
        flux = (left * (0 - mean) + right * (mean - 30)) / 2
        text = self.summary(wall, "unsteady")
        self.assertIn(f"Heat flux range: {flux:.2f} ~ {flux:.2f} W/m²", text)
        self.assertIn(f"Average heat flux: {flux:.2f} W/m²", text)
        self.assertIn(f"Maximum heat flux magnitude: {abs(flux):.2f} W/m²", text)
        self.assertIn("Time integration: exact", text)
        exergy = 0.01 * (10 + KELVIN) * (flux / (mean + KELVIN)) ** 2
        self.assertAlmostEqual(wall.results["unsteady"]["CXcR"].item(), exergy, places=12)
        solve(wall, np.zeros(2), np.full(2, 30.0), 20.0, 60)
        self.assertIn("Time integration: crank-nicolson", self.summary(wall, "unsteady"))

    def test_summary_shows_the_exergy_balance(self) -> None:
        """The printed balance holds the average of each term and both air films."""
        wall = layered_wall()
        boundary = 15 + 5 * np.sin(2 * np.pi * np.arange(25) / 24)
        wall.solve_periodic_exergy_conduction(boundary[::-1], boundary, np.full(25, 20.0), 3600)
        result = wall.results["periodic"]
        text = self.summary(wall, "periodic")
        for label, value in (
            ("Entering through the left boundary", result["X_in"].mean()),
            ("Leaving through the right boundary", result["X_out"].mean()),
            ("Stored in the wall", result["X_stored"].sum() / 24),
            ("Consumed in the wall", result["CXcR"].sum() / 24),
            ("Consumed in the air films", (result["CXcR_film_left"] + result["CXcR_film_right"]).mean()),
            ("Residual of the grid and time step", result["X_residual"].mean()),
        ):
            self.assertIn(f"{label}: {value:.6f} W/m²", text)

    def test_periodic_summary_names_the_period(self) -> None:
        """A periodic run reports its period and the exergy consumed in it."""
        wall = layered_wall()
        boundary = 15 + 5 * np.sin(2 * np.pi * np.arange(25) / 24)
        wall.solve_periodic_exergy_conduction(boundary, boundary, boundary, 3600, "exact")
        text = self.summary(wall, "periodic")
        self.assertIn("Repeating period: 24.0 hours", text)
        self.assertIn("Time integration: exact", text)
        total = wall.results["periodic"]["CXcR"].sum() * 3.6
        self.assertIn(f"Total wall exergy consumption: {total:.6f} kJ/m²", text)

    def test_summary_describes_the_requested_simulation(self) -> None:
        """A pseudo-unsteady run has no time step, so it reports a rate and no time integral."""
        wall = layered_wall()
        solve(wall, np.full(25, 5.0), np.full(25, 5.0), 5.0, 3600)
        wall.solve_pseudo_unsteady_exergy_conduction(
            np.full(3, 12.0), np.zeros(3), np.full(3, 22.0)
        )
        self.assertIn("Time steps: 24", self.summary(wall, "unsteady"))
        text = self.summary(wall, "pseudo_unsteady")
        self.assertIn("Time steps: 3", text)
        self.assertNotIn("kJ/m²", text)
        self.assertNotIn("Time interval", text)
        rate = wall.results["pseudo_unsteady"]["CXcR"][0].sum()
        self.assertIn(f"Average wall exergy consumption rate: {rate:.6f} W/m²", text)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun == 0 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
