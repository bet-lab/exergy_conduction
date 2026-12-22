# Changelog

Changes that affect numerical results, printed values or installation.

## Unreleased

- `solve_unsteady_exergy_conduction` now uses the mean of the boundary temperatures at the
  start and end of each step. It previously used the start value for the whole step, which
  delayed boundary changes by half a step. For a 20 cm concrete slab with a daily sine on one
  face, the former daily exergy consumption was 45% too high with `dt=3600`, 4.5% with
  `dt=600` and 0.06% with `dt=10`, each relative to the new scheme with `dt=10`. In seven
  sampled cases of the PU–FU comparison (`paper/PU_vs_FU_homogeneous`, `dt=10`), the
  percentage error metric changes by at most 0.05 percentage points. The data files in this
  repository predate this change.
- The same method computes the matrices of a time step once per simulation instead of once per
  step. For double-precision input the results agree with the former code to within round-off,
  and a 51,840-step run of a 10-cell or 100-cell wall is about 30 times faster. A wall with a
  single cell no longer raises an `IndexError`.
- Layer properties, air-film coefficients and temperatures of any number type are converted to
  double precision by every solver, so `float32` input no longer makes temperatures drift. A
  NumPy zero for a coefficient or a property used as a divisor now raises
  `ZeroDivisionError`, as a Python zero already did. Lists and pandas Series are read in stored
  order like arrays; the former unsteady solver looked up the integer labels of a boundary
  Series. Masked values become `NaN`, which the periodic solver rejects; the pseudo-unsteady
  solver used to return 0 K where a boundary was masked.
- `solve_unsteady_exergy_conduction` accepts `method="exact"`, which integrates the discretized
  wall over each step without a time-stepping error. The default stays `"crank-nicolson"`. The
  unsteady results name their method in the new entry `method`, and the printed summary shows
  it.
- The new `solve_periodic_exergy_conduction` returns the repeating state for boundary
  temperatures of one period, without an initial temperature or warm-up periods. Its results are
  stored under `periodic` with the entries of the unsteady results.
- All results hold the exergy balance of the wall with its air films in the new entries `X_in`,
  `X_out`, `X_stored`, `CXcR_film_left`, `CXcR_film_right` and `X_residual`, and the printed summary
  shows it. `CXcR` still covers the wall alone.
- `paper/PU_vs_FU_homogeneous` has a new script, `Run.1 kCErrorRefined.py`, that recalculates the
  Run.1 error map on a grid of 0.1 to 1 mm. The 1 cm cells of the original scripts are too coarse
  for low conductivity: they understate the error by 5.1 percentage points at k = 0.01 W/mK and
  C = 10 MJ/m³K, 0.56 for rubber and 0.03 for concrete. The new result is in
  `data/kCError_refined_alpha.csv`. The existing data files and figures are unchanged.
- `solve_unsteady_exergy_conduction` raises a `RuntimeWarning` when temperatures leave the
  range set by the initial and boundary temperatures.
- `print_simulation_summary` reports the total exergy consumption of the wall, without the air films,
  as a time integral in kJ/m². It previously added up rates, so the value depended on the number of
  steps. It also reports the time interval, the duration and the average rate over the whole wall.
  The heat flux range, average and maximum of an unsteady run now describe the averages over the
  time steps instead of the values at the step starts.
- Installing the package brings in NumPy, pandas and tqdm only. The figure and notebook
  packages moved to the `figures` dependency group, which `uv sync` still installs by default.
