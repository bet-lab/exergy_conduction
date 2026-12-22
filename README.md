# Exergy Conduction

A Python library for simulating one-dimensional heat conduction and exergy conduction through multi-layer solid materials. This library provides tools for analyzing thermal performance and exergy consumption in solid materials using both unsteady-state and pseudo-unsteady-state methods.

## Overview

The `exergy-conduction` library enables detailed thermal and exergy analysis of multi-layer solid assemblies. It solves transient heat conduction problems with the Crank–Nicolson scheme or with exact time integration, and calculates exergy consumption rates throughout the material layers.

### Key Concepts

- **Unsteady-State Exergy Conduction**: Solves transient heat conduction equations considering thermal mass effects, providing time-dependent temperature and exergy consumption profiles.

- **Periodic Exergy Conduction**: Solves the same equations for boundary temperatures that repeat forever, such as a design day, without an initial temperature or warm-up days.

- **Pseudo-Unsteady-State Exergy Conduction**: Assumes steady-state conditions at each time step, calculating exergy consumption based on instantaneous temperature gradients without considering thermal mass.

## Features

- **Multi-Layer Material Modeling**: Define complex multi-layer assemblies with multiple material layers
- **Unsteady-State Simulation**: Transient heat conduction analysis with thermal mass effects
- **Periodic Simulation**: Repeating state of a daily or yearly cycle in one call
- **Pseudo-Unsteady-State Simulation**: Steady-state analysis at each time step
- **Flexible Boundary Conditions**: Support for fixed temperature and convection boundary conditions
- **Two Time Integration Methods**: Crank–Nicolson (default), or exact integration that stays free of oscillations at any time step
- **Comprehensive Results**: Temperature profiles, heat fluxes, and exergy consumption rates
- **Built-in Unit Conversions**: Temperature conversion utilities and unit constants

## Installation

### Requirements

- Python >= 3.12
- NumPy >= 2.3.2
- Pandas >= 2.3.1
- tqdm >= 4.67.1

### Install the Solver

```bash
pip install -e .
```

This installs the package with NumPy, pandas and tqdm only.

### Install the Figure and Notebook Packages

The notebooks and plotting scripts also use Jupyter, Matplotlib, SciPy, openpyxl and a pinned
revision of dartwork-mpl. They are in the `figures` dependency group, which uv installs by
default:

```bash
uv sync
```

Use `uv sync --no-default-groups` for the solver alone. pip does not read the pinned
dartwork-mpl revision, so install the figure environment with uv.

## Regression and dependency checks

Run the same commands as GitHub Actions from the repository root with uv 0.12.9.

```bash
uv run --no-project --python 3.12 scripts/check.py locked 3.12
uv run --no-project --python 3.12 scripts/check.py candidate 3.12
uv run --no-project --python 3.12 scripts/check.py probe 3.15
```

The first Python version runs the script. The last argument selects the interpreter under
test and also accepts its executable path. Each invocation uses a fresh environment with
single-threaded numerical and install settings. The `locked` and `probe` modes first install
the solver without the `figures` group and run the exergy suite, then add the group. Every
mode then prints the full installed versions, verifies dependency compatibility and the
dartwork-mpl Git revision, checks the installed package import, and renders a small heatmap
with the research plotting style. The TDMA suite reports maximum absolute deviations for 99
stationary profiles and one transient Crank–Nicolson mode. The exergy suite compares a daily
cycle with the analytical slab solution, a step change with the semi-infinite solid and the
periodic solution with a long unsteady run. It also checks the energy balance of random walls and
compares steady exergy consumption with entropy generation through a layered wall with air films.

- **Locked CI** verifies that `uv.lock` matches the project metadata and installs it with a
  non-editable project build. Pull requests to `main` run Python 3.12 and 3.14. Changes
  outside `README.md` and `docs/` also run 3.13. Pushes to `main`, monthly runs and published
  releases run all three.
- **Stable dependency candidates** resolve the highest compatible stable versions under
  the solver requirements and the `figures` group on Python 3.12–3.14. They use the
  existing dartwork-mpl Git URL and commit. Manually dispatched runs report the
  versions or the point of failure in the job log and retain logs from the check step.
- **CPython 3.15 preflight** checks the existing lock in the manually dispatched
  compatibility workflow. Install stable CPython 3.15 before running this check locally.
  Interpreter setup, installation and regression failures appear in the preflight job.
  The supported pull-request matrix covers 3.12–3.14.

Dependabot proposes grouped monthly `uv.lock` updates. Locked CI rejects changes outside
the lockfile on Dependabot pull requests and checks the protected dartwork-mpl Git URL and
commit on every run. Review the Python minimum annually against CPython's release
lifecycle, scientific dependency availability, and downstream environments. Evaluate a
change to the minimum with locked installs and regression runs before editing
`requires-python` and the CI matrix.

## Usage Examples

### Example 1: Single-Layer Construction - Unsteady-State Simulation

```python
import numpy as np
from exergy_conduction.main import Layer, Construction

# Define material properties for concrete
concrete = Layer(
    L=0.2,          # Thickness: 20 cm
    dx=0.01,        # Discretization: 1 cm
    k=1.4,          # Thermal conductivity [W/mK]
    c=880,          # Specific heat capacity [J/kgK]
    rho=2400        # Density [kg/m³]
)

# Create multi-layer assembly
assembly = Construction(layers=[concrete])

# Define boundary conditions (24 hours, one value per minute including both ends)
dt = 60                              # Time step: 1 minute [s]
points = 24 * 3600 // dt + 1
T_left = np.full(points, 5.0)        # Left boundary temperature [°C]
T_right = np.full(points, 20.0)      # Right boundary temperature [°C]
T_env = np.full(points, 10.0)        # Environment temperature for exergy [°C]
T_initial = 12.5                     # Initial temperature [°C]

# Run unsteady-state simulation
assembly.solve_unsteady_exergy_conduction(
    T0=T_env,
    Left_BC=T_left,
    Right_BC=T_right,
    T_init=T_initial,
    dt=dt
)

# Access results
results = assembly.results['unsteady']
temperatures = results['T']          # Node temperatures [K]
heat_flux = results['q']             # Heat flux [W/m²]
exergy_consumption = results['CXcR']  # Exergy consumption rate [W/m²]

# Print simulation summary
assembly.print_simulation_summary('unsteady')
```

### Example 2: Multi-Layer Assembly with Convection Boundaries

```python
import numpy as np
from exergy_conduction.main import Layer, Construction

# Define multiple layers
layer1 = Layer(L=0.02, dx=0.01, k=0.7, c=1000, rho=1800)
layer2 = Layer(L=0.10, dx=0.01, k=0.04, c=1030, rho=30)
layer3 = Layer(L=0.15, dx=0.01, k=1.4, c=880, rho=2400)
layer4 = Layer(L=0.02, dx=0.01, k=0.7, c=1000, rho=1800)

# Create multi-layer assembly
assembly = Construction(layers=[
    layer1,
    layer2,
    layer3,
    layer4
])

# Set convection boundary conditions
assembly.boundary_layer(
    h_c_left=25.0,   # Left boundary convection coefficient [W/m²K]
    h_c_right=8.0    # Right boundary convection coefficient [W/m²K]
)

# Define time-varying boundary conditions
dt = 60                                            # 1 minute time step [s]
time = np.arange(24 * 3600 // dt + 1) * dt         # 24 hours including both ends [s]
T_left = 10 + 5 * np.sin(2 * np.pi * time / 86400) # Sinusoidal left boundary temp [°C]
T_right = np.full(len(time), 22.0)                 # Constant right boundary temp [°C]
T_env = np.full(len(time), 12.0)                   # Environment temp [°C]
T_initial = 15.0                                   # Initial temp [°C]

# Run simulation
assembly.solve_unsteady_exergy_conduction(
    T0=T_env,
    Left_BC=T_left,
    Right_BC=T_right,
    T_init=T_initial,
    dt=dt
)

# Access layer-specific results
print(f"Total thickness: {assembly.thick:.3f} m")
print(f"Total thermal resistance: {assembly.R_tot:.4f} m²K/W")
print(f"Number of discretization nodes: {assembly.DN}")
```

### Example 3: Pseudo-Unsteady-State Simulation

```python
import numpy as np
from exergy_conduction.main import Layer, Construction

# Define material layer
concrete = Layer(L=0.2, dx=0.01, k=1.4, c=880, rho=2400)
assembly = Construction(layers=[concrete])

# Set convection boundaries
assembly.boundary_layer(h_c_left=25.0, h_c_right=8.0)

# Define boundary conditions
hours = 24
T_left = 10 + 5 * np.sin(2 * np.pi * np.arange(hours) / 24)
T_right = np.array([22.0] * hours)
T_env = np.array([12.0] * hours)

# Run pseudo-unsteady simulation
assembly.solve_pseudo_unsteady_exergy_conduction(
    T0=T_env,
    Left_BC=T_left,
    Right_BC=T_right
)

# Access results
results = assembly.results['pseudo_unsteady']
temperatures = results['T']              # Node temperatures [K]
interface_temps = results['T_intf_BC']   # Interface temperatures [K]
heat_flux = results['q']                 # Heat flux [W/m²]
exergy_consumption = results['CXcR']     # Exergy consumption rate [W/m²]

# Compare with unsteady results
print("Pseudo-unsteady simulation completed")
print(f"Average heat flux: {heat_flux.mean():.2f} W/m²")
print(f"Average exergy consumption rate: {exergy_consumption.sum(axis=1).mean():.6f} W/m²")
```

### Example 4: Periodic Simulation

Results for a repeating day should not depend on the initial temperature. The unsteady solver
needs enough warm-up days for that; the periodic solver returns the repeating day directly.

```python
import numpy as np
from exergy_conduction.main import Layer, Construction

insulation = Layer(L=0.10, dx=0.01, k=0.04, c=1030, rho=30)
concrete = Layer(L=0.20, dx=0.01, k=1.4, c=880, rho=2400)
assembly = Construction(layers=[insulation, concrete])
assembly.boundary_layer(h_c_left=25.0, h_c_right=8.0)

# One day including both ends, so the first and last values are equal
dt = 600
time = np.arange(24 * 3600 // dt + 1) * dt
T_outdoor = 2 + 6 * np.sin(2 * np.pi * time / 86400)
T_indoor = np.full(len(time), 20.0)

assembly.solve_periodic_exergy_conduction(
    T0=T_outdoor,
    Left_BC=T_outdoor,
    Right_BC=T_indoor,
    dt=dt
)

results = assembly.results['periodic']
print(f"Exergy consumption: {results['CXcR'].sum() * dt / 1000:.2f} kJ/m² per day")
assembly.print_simulation_summary('periodic')
```

## API Reference

### Helper Functions

#### `C2K(temp_C: float) -> float`
Convert temperature from Celsius to Kelvin.

**Parameters:**
- `temp_C`: Temperature in Celsius [°C]

**Returns:**
- Temperature in Kelvin [K]

#### `K2C(temp_K: float) -> float`
Convert temperature from Kelvin to Celsius.

**Parameters:**
- `temp_K`: Temperature in Kelvin [K]

**Returns:**
- Temperature in Celsius [°C]

#### `midpoint_interpolate(mat: np.ndarray, axis: int) -> np.ndarray`
Calculate midpoint values between consecutive elements along specified axis.

**Parameters:**
- `mat`: Input array (1D or 2D)
- `axis`: Axis along which to interpolate (0: row direction, 1: column direction)

**Returns:**
- Array with midpoint values (one element smaller along specified axis)

#### `eliminate_last_row(mat: np.ndarray) -> np.ndarray`
Remove the last row from an array. Used for adjusting results when extra time steps are calculated.

### Layer Class

Represents a single material layer in a multi-layer solid assembly.

#### Parameters

- `L` (float): Layer thickness [m]
- `dx` (float): Spatial discretization size [m]
- `k` (float): Thermal conductivity [W/mK]
- `c` (float): Specific heat capacity [J/kgK]
- `rho` (float): Density [kg/m³]

#### Properties (Auto-calculated)

- `DN` (int): Number of discretization nodes
- `C` (float): Volumetric heat capacity [J/m³K] = `c * rho`
- `R` (float): Thermal resistance [m²K/W] = `dx / k`
- `K` (float): Thermal conductance [W/m²K] = `k / dx`
- `alpha` (float): Thermal diffusivity [m²/s] = `k / C`

#### Example

```python
layer = Layer(L=0.2, dx=0.01, k=1.4, c=880, rho=2400)
print(f"Thermal resistance: {layer.R:.4f} m²K/W")
print(f"Number of nodes: {layer.DN}")
```

### Construction Class

Represents a multi-layer solid assembly with methods for thermal and exergy analysis.

#### Initialization

```python
Construction(layers: List[Layer])
```

**Parameters:**
- `layers`: List of `Layer` objects in order from left to right

#### Properties (Auto-calculated)

- `layer_num` (int): Number of layers
- `DN` (int): Total number of discretization nodes
- `thick` (float): Total thickness [m]
- `R_tot` (float): Total thermal resistance [m²K/W]
- `K_tot` (float): Total thermal conductance [W/m²K]
- `node_pos` (np.ndarray): Node center positions from left surface [cm]
- `node_pos_with_BC` (np.ndarray): Node positions including boundaries [cm]
- `cell_surf_pos` (np.ndarray): Cell surface positions [cm]

#### Methods

##### `boundary_layer(h_c_left=None, h_c_right=None)`

Set convection heat transfer coefficients at boundaries.

**Parameters:**
- `h_c_left` (float, optional): Left boundary convection coefficient [W/m²K]. Default: `None` (infinite, fixed temperature)
- `h_c_right` (float, optional): Right boundary convection coefficient [W/m²K]. Default: `None` (infinite, fixed temperature)

**Note:** When convection coefficients are set, boundary conditions represent fluid/air node temperatures rather than surface temperatures. This is applicable to any convective heat transfer scenario, not limited to air.

##### `solve_unsteady_exergy_conduction(T0, Left_BC, Right_BC, T_init, dt, method="crank-nicolson")`

Solve unsteady-state exergy conduction problem. Element `n` of each input array is the value
at time `n * dt`, and boundary temperatures vary linearly within a step. See
[Time Step](#time-step) for choosing `dt` and `method`.

**Parameters:**
- `T0` (np.ndarray): Environment temperature array [°C], shape `(tN,)`
- `Left_BC` (np.ndarray): Left boundary temperature array [°C], shape `(tN,)`
- `Right_BC` (np.ndarray): Right boundary temperature array [°C], shape `(tN,)`
- `T_init` (float): Initial temperature [°C]
- `dt` (float): Time step [s]
- `method` (str): Time integration method, `"crank-nicolson"` or `"exact"`

**Returns:**
- None (results stored in `self.results['unsteady']`)

**Results Dictionary:**
- `T`: Node temperatures [K], shape `(tN-1, DN)`
- `T_L`: Left surface temperatures [K], shape `(tN-1, DN)`
- `T_R`: Right surface temperatures [K], shape `(tN-1, DN)`
- `q`: Average heat flux [W/m²], shape `(tN-1, DN)`
- `q_in`: Incoming heat flux [W/m²], shape `(tN-1, DN)`
- `q_out`: Outgoing heat flux [W/m²], shape `(tN-1, DN)`
- `T_half`: Node temperatures averaged over each step [K], shape `(tN-1, DN)`
- `T_L_half`: Left surface temperatures averaged over each step [K], shape `(tN-1, DN)`
- `T_R_half`: Right surface temperatures averaged over each step [K], shape `(tN-1, DN)`
- `T0_half`: Environment temperatures averaged over each step [K], shape `(tN-1, 1)`
- `q_half`, `q_in_half`, `q_out_half`: Heat fluxes averaged over each step [W/m²], shape `(tN-1, DN)`
- `CXcR`: Exergy consumption rate of the wall [W/m²], shape `(tN-1, DN)`
- `X_in`, `X_out`: Exergy flow through the left and right boundary [W/m²], shape `(tN-1,)`. Positive
  from left to right, like the heat flux.
- `X_stored`: Exergy storage rate [W/m²], shape `(tN-1, DN)`
- `CXcR_film_left`, `CXcR_film_right`: Exergy consumption rate of the air films [W/m²], shape
  `(tN-1,)`. Zero without a convection coefficient.
- `X_residual`: Part of the exergy balance that the other entries leave open [W/m²], shape `(tN-1,)`
- `dt`: Time step [s]
- `method`: Time integration method
- `simulation_type`: 'unsteady'

**Notes:**
- Results arrays have `tN-1` rows because the last time step is eliminated (see `eliminate_last_row` function).
- With `"crank-nicolson"`, step averages are the mean of the values at the two ends of the step,
  and the first row of `q`, `q_in` and `q_out` is zero. With `"exact"`, step averages are true
  time averages and the first row holds the heat flux at the initial time.

##### `solve_periodic_exergy_conduction(T0, Left_BC, Right_BC, dt, method="crank-nicolson")`

Solve the state that `solve_unsteady_exergy_conduction` approaches when one period of boundary
temperatures repeats forever. The period is split into its harmonics, and the response of the wall to
each of them is calculated directly. No warm-up periods are needed, however slowly the wall settles.

**Parameters:**
- `T0`, `Left_BC`, `Right_BC` (np.ndarray): Environment and boundary temperatures [°C] of one
  period, shape `(tN,)`. They include both ends of the period, so the first and last values must
  be equal (to within 10⁻⁶ K; the first one is used). If the end is missing, append the first value:
  `np.append(T0, T0[0])`.
- `dt` (float): Time step [s]
- `method` (str): Time integration method, as for the unsteady solver

**Returns:**
- None (results stored in `self.results['periodic']`)

**Results Dictionary:** the entries and shapes of the unsteady results. The `tN-1` rows cover one
period. The first row of `q`, `q_in` and `q_out` holds the heat flux at that time for both methods.

**Raises:** `ValueError` if the arrays differ in length, contain missing values or do not end at
their first value, or if `dt` is not positive. Earlier results then stay as they were.

##### `solve_pseudo_unsteady_exergy_conduction(T0, Left_BC, Right_BC)`

Solve pseudo-unsteady-state exergy conduction problem.

**Parameters:**
- `T0` (np.ndarray): Environment temperature array [°C], shape `(tN,)`
- `Left_BC` (np.ndarray): Left boundary temperature array [°C], shape `(tN,)`
- `Right_BC` (np.ndarray): Right boundary temperature array [°C], shape `(tN,)`

**Returns:**
- None (results stored in `self.results['pseudo_unsteady']`)

**Results Dictionary:**
- `T`: Node temperatures [K], shape `(tN, DN)`
- `T_intf`: Interface temperatures [K], shape `(tN, DN)`
- `T_surf_left`: Left surface temperatures [K], shape `(tN, 1)`
- `T_surf_right`: Right surface temperatures [K], shape `(tN, 1)`
- `T_intf_BC`: Interface temperatures with boundaries [K], shape `(tN, DN+1)`
- `q`: Heat flux [W/m²], shape `(tN, 1)` (spatially constant)
- `q_intf`: Interface heat flux [W/m²], shape `(tN, DN+1)`
- `q_node`: Node heat flux [W/m²], shape `(tN, DN)`
- `CXcR`: Exergy consumption rate of the wall [W/m²], shape `(tN, DN)`
- `X_in`, `X_out`: Exergy flow through the left and right boundary [W/m²], shape `(tN,)`. Positive
  from left to right, like the heat flux.
- `X_stored`: Exergy storage rate [W/m²], shape `(tN, DN)`. Zero, because a
  steady state stores nothing.
- `CXcR_film_left`, `CXcR_film_right`: Exergy consumption rate of the air films [W/m²], shape
  `(tN,)`. Zero without a convection coefficient.
- `X_residual`: Part of the exergy balance that the other entries leave open [W/m²], shape `(tN,)`
- `R_L_cumsum`: Cumulative left resistances
- `R_cumsum`: Cumulative resistances
- `simulation_type`: 'pseudo_unsteady'

##### `print_simulation_summary(simulation_type='unsteady')`

Print comprehensive simulation summary.

**Parameters:**
- `simulation_type` (str): Type of simulation ('unsteady', 'periodic' or 'pseudo_unsteady')

**Output includes:**
- Construction information (layers, thickness, nodes, thermal resistance)
- Simulation information (time steps, and time interval and duration for unsteady and periodic results)
- Boundary condition information
- Temperature analysis (ranges, variations)
- Heat flux analysis
- Exergy consumption analysis: average rate over the whole wall [W/m²] and, for unsteady and
  periodic results, the total over the simulated time or period [kJ/m²]
- Exergy balance: average rates [W/m²], including the air films
- Layer details

##### `get_results(simulation_type='unsteady')`

Get results dictionary for specified simulation type.

**Parameters:**
- `simulation_type` (str): Type of simulation ('unsteady', 'periodic' or 'pseudo_unsteady')

**Returns:**
- Dictionary containing simulation results, or `None` if not available

##### `list_available_results()`

List all available simulation results.

**Returns:**
- None (prints available results to console)

## Units and Conventions

### Temperature Units
- Input temperatures: Celsius [°C]
- Internal calculations: Kelvin [K]
- Output temperatures: Kelvin [K] (convert using `K2C()` if needed)

### Thermal Properties
- Thermal conductivity (`k`): [W/mK]
- Specific heat capacity (`c`): [J/kgK]
- Density (`rho`): [kg/m³]
- Volumetric heat capacity (`C`): [J/m³K]
- Thermal resistance (`R`): [m²K/W]
- Thermal conductance (`K`): [W/m²K]
- Thermal diffusivity (`alpha`): [m²/s]

### Spatial Units
- Thickness (`L`): [m]
- Discretization (`dx`): [m]
- Node positions: [cm] (converted from meters)

### Time Units
- Time step (`dt`): [s]
- Time arrays: Number of time steps

### Heat Transfer
- Heat flux (`q`): [W/m²]
- Convection coefficient (`h_c`): [W/m²K]
- Exergy flow, storage and consumption rates (`X_in`, `X_stored`, `CXcR`, ...): [W/m²]

## Notes

### Boundary Conditions

1. **Fixed Temperature Boundaries** (default):
   - When `boundary_layer()` is not called or coefficients are `None`, boundaries represent surface temperatures directly.
   - `h_c_left` and `h_c_right` are set to infinity.

2. **Convection Boundaries**:
   - When convection coefficients are specified, boundary conditions represent fluid/air node temperatures.
   - Surface temperatures are calculated considering convection resistance.
   - The relationship: `T_surface = f(T_fluid, T_node, R_convection, R_material)`

### Unsteady, Periodic and Pseudo-Unsteady Methods

- **Unsteady-State**: Considers thermal mass effects. Temperature changes propagate through the material over time. Requires initial temperature and time step. More computationally intensive but physically accurate for transient analysis.

- **Periodic**: The unsteady solution after so many repetitions of the same period that the initial temperature no longer matters. Physically as accurate as the unsteady method. Requires boundary temperatures that end where they started.

- **Pseudo-Unsteady-State**: Assumes steady-state at each time step. No thermal mass effects. Faster computation but less accurate for rapid temperature changes. Suitable for quasi-steady conditions.

### Discretization Requirements

- Layer thickness `L` must be divisible by discretization size `dx`.
- The library automatically calculates the number of nodes: `DN = L / dx`
- Each layer can have different `dx` values.
- Heat flux is a temperature difference times `k / dx`, so round-off in the temperatures shows up in
  very thin metal cells: 10⁻¹² K is 0.002 W/m² in copper cells of 0.2 µm, and more in thinner ones.

### Time Step

**`method="crank-nicolson"`** (default) uses the mean of the old and new boundary temperatures.
A sudden temperature change combined with a large `dt` makes the solution oscillate. The solver
raises a `RuntimeWarning` when this pushes a node temperature more than 1 mK outside the range
of the initial and boundary temperatures up to that time, which real conduction cannot do. The
periodic solver compares with the boundary temperatures of the whole period. Oscillations inside
the range raise no warning.

Temperatures stay in range when every cell satisfies `dt * (1/R_L + 1/R_R) <= 2 * dx * C`,
where `R_L` and `R_R` are the resistances to the neighbouring nodes or boundaries. For a
uniform layer of at least two cells with fixed surface temperatures this is
`dt <= 2 * dx**2 / (3 * alpha)`, about 100 s in Example 1. The condition is sufficient, not necessary: smoothly varying boundaries
can give accurate results with larger steps.

**`method="exact"`** solves the discretized wall exactly in time for boundary temperatures that
vary linearly within a step. It never oscillates, and for temperatures and heat `dt` only has to
resolve the boundary data. Example 1 with ten-minute steps:

```python
assembly.solve_unsteady_exergy_conduction(
    T_env[::10], T_left[::10], T_right[::10], T_initial, dt=600, method="exact"
)
```

Errors in Example 1 over 24 hours, relative to `method="exact"` with one-second steps:

| `dt` | Method | Largest temperature error | Heat through the left face | Exergy consumption |
|---|---|---|---|---|
| 60 s | crank-nicolson | 0.25 K | −0.7% | −0.4% |
| 600 s | crank-nicolson | 3.6 K | −6.6% | −1.7% |
| 600 s | exact | below 0.001 K | below 0.001% | −0.3% |
| 3600 s | exact | below 0.001 K | below 0.001% | −1.1% |

With both methods, the exergy consumption of a step uses the average heat flux, temperature and
environment temperature of that step. The estimate can be too high or too low when conditions
change within a step, and can vanish when the flux reverses. Reduce `dt` until the exergy
consumption no longer changes. Neither method removes the error of a coarse grid (`dx`).

### Exergy Balance

`CXcR` covers the cells of the wall. Heat also passes the air films set by `boundary_layer`, and
these consume exergy too: in a 20 cm concrete wall (`k=1.4`) between 0 °C and 20 °C air with
coefficients of 25 and 8 W/m²K, the films account for 53% of the total. Every result holds the whole
balance, in rates [W/m²] for each row:

```
X_in = X_out + sum(X_stored) + sum(CXcR) + CXcR_film_left + CXcR_film_right + X_residual
```

- Heat `q` at temperature `T` carries the exergy `q * (1 - T0 / T)`. `X_in` and `X_out` use the
  boundary temperatures, which are air temperatures when a film is present.
- A cell stores `C * dx * (dT - T0 * ln(T_end / T_start)) / dt`, with the mean `T0` of the step. If
  `T0` varies, this need not add up to zero over a closed cycle, because the state from which exergy
  is counted moves with `T0`.
- `X_residual` shows how well the terms close, not how accurate each one is. All of them use one
  temperature and flux per cell and step. Once `dx` and `dt` resolve the temperature changes, the
  residual falls with their square, down to round-off. A large value means that at least one term is
  inaccurate, possibly a film rather than `CXcR`. A small value is no proof, because errors can
  cancel: when a flux reverses within a step, both the consumption and the residual can be zero.
  Reduce `dx` and `dt` until the terms you use no longer change.
- In the first step of an unsteady run with `"crank-nicolson"`, `CXcR` starts from a zero heat flux.
  The other terms use the real one, so the missing consumption appears in `X_residual`.

### Result Storage

Results are stored in two ways:
1. `self.results[simulation_type]`: Dictionary with all results
2. Direct attributes: `self.T`, `self.q`, `self.CXcR`, etc. (for backward compatibility)

## References

The TDMA solver implementation follows:
- Reference: https://doi.org/10.1016/j.ijheatmasstransfer.2017.09.057 [Appendix B - Eq.(B7)]

## License

MIT. See [LICENSE](LICENSE).
