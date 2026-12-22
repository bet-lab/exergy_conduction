"""
Recalculate the Run.1 error map on a grid that resolves low thermal conductivity.

Run.1 compares the daily exergy consumption of the unsteady and the pseudo-unsteady solution for a
10 cm wall whose left face follows a daily sine. Its 1 cm cells are too coarse for low k, where the
daily wave only reaches a few millimetres into the wall.

The percentage error depends on k and C through the thermal diffusivity alpha = k/C alone: at equal
alpha both temperature fields are the same and both exergy consumptions are proportional to k. One
curve over alpha therefore holds the whole map, and `--table` expands it to rows of k and columns of C.

Usage:
    python "Run.1 kCErrorRefined.py"                      # writes ../data/kCError_refined_alpha.csv
    python "Run.1 kCErrorRefined.py" --table kCError.csv  # also writes the table that Fig.6 reads

The table has k = 0.01, 0.02, ..., 100 W/mK in rows and, by default, the 401 heat capacities from 1 to
5 MJ/m3K that Fig.6 expects. `--capacity 5 10 501` gives the range of "Run.1 kCErrorCPUMAX.py". An
existing table is never overwritten.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import exergy_conduction as exc

DAY = 86400       # Period [s]
LENGTH = 0.1      # Wall thickness [m]
AMPLITUDE = 10    # Amplitude of the left face temperature [K]
MEAN = 20         # Mean temperature of both faces [°C]
DT = 10           # Time step [s], as in Run.1

# (thickness, cell size) [m] from the left face: the wave decays over 5 mm at the lowest alpha
REFINED = [(0.01, 0.0001), (0.01, 0.00025), (0.08, 0.001)]
RUN1 = [(LENGTH, 0.01)]

ALPHA = np.logspace(-9, -4, 1001)  # k/C for k = 0.01-100 W/mK and C = 1-10 MJ/m3K [m2/s]
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "kCError_refined_alpha.csv"


def error_percent(alpha: float, cells: list[tuple[float, float]], dt: float = DT) -> float:
    """
    Return the percentage error of the pseudo-unsteady daily exergy consumption, as defined in Run.1.

    The periodic solver replaces the five warm-up days of Run.1. `alpha` is reached with k = 1 W/mK.
    """
    wall = exc.Construction([exc.Layer(L=L, dx=dx, k=1.0, c=1 / alpha / 1000, rho=1000) for L, dx in cells])
    time = np.arange(DAY // dt + 1) * dt
    left = MEAN + AMPLITUDE * np.sin(2 * np.pi * time / DAY)
    right = np.full(len(time), float(MEAN))
    wall.solve_periodic_exergy_conduction(left, left, right, dt, method="exact")
    wall.solve_pseudo_unsteady_exergy_conduction(left[:-1], left[:-1], right[:-1])
    unsteady = wall.results["periodic"]["CXcR"].sum()
    pseudo = wall.results["pseudo_unsteady"]["CXcR"].sum()
    return abs((unsteady - pseudo) / unsteady) * 100


def analytical_error_percent(alpha: float) -> float:
    """
    Return the same error from the closed-form temperature of a slab with a sinusoidal face temperature.

    The temperature is MEAN + Im(A sinh(m (L - x)) / sinh(m L) exp(i w t)) with m = sqrt(i w / alpha).
    Exergy consumption per unit conductivity is T0 (dT/dx)^2 / T^2, integrated by Gauss quadrature
    over the wall and by equal steps over the day.
    """
    omega = 2 * np.pi / DAY
    node, weight = np.polynomial.legendre.leggauss(400)
    x, weight = LENGTH * (node + 1) / 2, LENGTH * weight / 2
    turn = np.exp(1j * omega * np.arange(720) * DAY / 720)[:, None]
    root = np.sqrt(1j * omega / alpha)
    scale = AMPLITUDE / np.sinh(root * LENGTH)
    mean = exc.C2K(MEAN)
    temperature = mean + (scale * np.sinh(root * (LENGTH - x)) * turn).imag
    gradient = (scale * root * np.cosh(root * (LENGTH - x)) * turn).imag
    left = mean + AMPLITUDE * turn.imag
    unsteady = ((left * (gradient / temperature) ** 2) @ weight).mean()
    pseudo = (left * (left - mean) ** 2 / (LENGTH * left * mean)).mean()
    return abs((unsteady - pseudo) / unsteady) * 100


def error_table(curve: pd.DataFrame, k: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Return the refined error [%] for every k [W/mK] (rows) and C [J/m3K] (columns)."""
    alpha = k[:, None] / C
    # Rounding can put the corners of the map a hair outside the curve, where np.interp holds the end value.
    if alpha.min() < 0.999 * curve["alpha_m2_per_s"].min() or alpha.max() > 1.001 * curve["alpha_m2_per_s"].max():
        raise SystemExit("k/C lies outside the calculated range of 1e-9 to 1e-4 m2/s")
    return np.interp(np.log(alpha), np.log(curve["alpha_m2_per_s"]), curve["error_percent"])


def main() -> None:
    """Calculate the curve, check it against the closed form, save it and expand it on request."""
    parser = argparse.ArgumentParser(description="Recalculate the Run.1 error map on a refined grid")
    parser.add_argument("--table", type=Path, help="also write the full k-C table to this new file")
    parser.add_argument("--capacity", nargs=3, type=float, default=(1, 5, 401), metavar=("MIN", "MAX", "COUNT"),
                        help="volumetric heat capacities of the table [MJ/m3K]")
    options = parser.parse_args()
    if options.table and options.table.exists():
        raise SystemExit(f"{options.table} exists; choose a new file name")

    rows = [(alpha, error_percent(alpha, REFINED), error_percent(alpha, RUN1), analytical_error_percent(alpha))
            for alpha in tqdm(ALPHA)]
    curve = pd.DataFrame(rows, columns=["alpha_m2_per_s", "error_percent", "error_percent_dx_1cm", "analytical"])
    deviation = (curve["error_percent"] - curve["analytical"]).abs().max()
    print(f"Largest deviation from the analytical solution: {deviation:.4f} percentage points")
    if not deviation < 0.02:
        raise SystemExit("The refined grid does not reproduce the analytical solution")
    curve = curve.drop(columns="analytical")
    curve.to_csv(OUTPUT, index=False, float_format="%.6g")
    print(f"Saved {OUTPUT}")

    if options.table:
        low, high, count = options.capacity
        table = error_table(curve, np.linspace(0.01, 100, 10000), np.linspace(low, high, int(count)) * 1e6)
        pd.DataFrame(table).to_csv(options.table, index=False, float_format="%.5g", mode="x")
        print(f"Saved {options.table}")


if __name__ == "__main__":
    main()
