# Exergy Conduction

A Python library for simulating one-dimensional exergy conduction through multi-layer building constructions. This library provides tools for analyzing thermal performance and exergy consumption in building envelopes using both unsteady-state and pseudo-unsteady-state methods.

## Overview

The `exergy-conduction` library enables detailed thermal and exergy analysis of building construction assemblies. It solves transient heat conduction problems using the Tri-Diagonal Matrix Algorithm (TDMA) and calculates exergy consumption rates throughout the construction layers.

### Key Concepts

- **Unsteady-State Exergy Conduction**: Solves transient heat conduction equations considering thermal mass effects, providing time-dependent temperature and exergy consumption profiles.

- **Pseudo-Unsteady-State Exergy Conduction**: Assumes steady-state conditions at each time step, calculating exergy consumption based on instantaneous temperature gradients without considering thermal mass.

## Features

- **Multi-Layer Construction Modeling**: Define complex building assemblies with multiple material layers
- **Unsteady-State Simulation**: Transient heat conduction analysis with thermal mass effects
- **Pseudo-Unsteady-State Simulation**: Steady-state analysis at each time step
- **Flexible Boundary Conditions**: Support for fixed temperature and convection boundary conditions
- **TDMA Solver**: Efficient tri-diagonal matrix algorithm for solving transient heat conduction
- **Comprehensive Results**: Temperature profiles, heat fluxes, and exergy consumption rates
- **Built-in Unit Conversions**: Temperature conversion utilities and unit constants

## Installation

### Requirements

- Python >= 3.11
- NumPy >= 2.3.2
- Pandas >= 2.3.1
- tqdm >= 4.67.1

### Install Dependencies

```bash
pip install numpy pandas tqdm
```

Or install from the project directory:

```bash
pip install -e .
```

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

# Create construction
wall = Construction(layers=[concrete])

# Define boundary conditions (24 hours, hourly data)
hours = 24
T_outdoor = np.array([5.0] * hours)  # Constant outdoor temperature [°C]
T_indoor = np.array([20.0] * hours)  # Constant indoor temperature [°C]
T_env = np.array([10.0] * hours)     # Environment temperature for exergy [°C]
T_initial = 12.5                     # Initial temperature [°C]
dt = 3600                            # Time step: 1 hour [s]

# Run unsteady-state simulation
wall.solve_unsteady_exergy_conduction(
    T0=T_env,
    Left_BC=T_outdoor,
    Right_BC=T_indoor,
    T_init=T_initial,
    dt=dt
)

# Access results
results = wall.results['unsteady']
temperatures = results['T']          # Node temperatures [K]
heat_flux = results['q']             # Heat flux [W/m²]
exergy_consumption = results['CXcR']  # Exergy consumption rate [W/m²]

# Print simulation summary
wall.print_simulation_summary('unsteady')
```

### Example 2: Multi-Layer Construction with Convection Boundaries

```python
import numpy as np
from exergy_conduction.main import Layer, Construction

# Define multiple layers
exterior_plaster = Layer(L=0.02, dx=0.01, k=0.7, c=1000, rho=1800)
insulation = Layer(L=0.10, dx=0.01, k=0.04, c=1030, rho=30)
concrete = Layer(L=0.15, dx=0.01, k=1.4, c=880, rho=2400)
interior_plaster = Layer(L=0.02, dx=0.01, k=0.7, c=1000, rho=1800)

# Create multi-layer construction
wall = Construction(layers=[
    exterior_plaster,
    insulation,
    concrete,
    interior_plaster
])

# Set convection boundary conditions
wall.boundary_layer(
    h_c_left=25.0,   # Outdoor convection coefficient [W/m²K]
    h_c_right=8.0    # Indoor convection coefficient [W/m²K]
)

# Define time-varying boundary conditions
hours = 24
time = np.arange(hours)
T_outdoor = 10 + 5 * np.sin(2 * np.pi * time / 24)  # Sinusoidal outdoor temp [°C]
T_indoor = np.array([22.0] * hours)                  # Constant indoor temp [°C]
T_env = np.array([12.0] * hours)                    # Environment temp [°C]
T_initial = 15.0                                     # Initial temp [°C]
dt = 3600                                            # 1 hour time step [s]

# Run simulation
wall.solve_unsteady_exergy_conduction(
    T0=T_env,
    Left_BC=T_outdoor,
    Right_BC=T_indoor,
    T_init=T_initial,
    dt=dt
)

# Access layer-specific results
print(f"Total thickness: {wall.thick:.3f} m")
print(f"Total thermal resistance: {wall.R_tot:.4f} m²K/W")
print(f"Number of discretization nodes: {wall.DN}")
```

### Example 3: Pseudo-Unsteady-State Simulation

```python
import numpy as np
from exergy_conduction.main import Layer, Construction

# Define construction
concrete = Layer(L=0.2, dx=0.01, k=1.4, c=880, rho=2400)
wall = Construction(layers=[concrete])

# Set convection boundaries
wall.boundary_layer(h_c_left=25.0, h_c_right=8.0)

# Define boundary conditions
hours = 24
T_outdoor = 10 + 5 * np.sin(2 * np.pi * np.arange(hours) / 24)
T_indoor = np.array([22.0] * hours)
T_env = np.array([12.0] * hours)

# Run pseudo-unsteady simulation
wall.solve_pseudo_unsteady_exergy_conduction(
    T0=T_env,
    Left_BC=T_outdoor,
    Right_BC=T_indoor
)

# Access results
results = wall.results['pseudo_unsteady']
temperatures = results['T']              # Node temperatures [K]
interface_temps = results['T_intf_BC']   # Interface temperatures [K]
heat_flux = results['q']                 # Heat flux [W/m²]
exergy_consumption = results['CXcR']     # Exergy consumption rate [W/m²]

# Compare with unsteady results
print("Pseudo-unsteady simulation completed")
print(f"Average heat flux: {heat_flux.mean():.2f} W/m²")
print(f"Total exergy consumption: {exergy_consumption.sum():.6f} W/m²")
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

Represents a single material layer in a construction assembly.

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

Represents a multi-layer construction assembly with methods for thermal and exergy analysis.

#### Initialization

```python
Construction(layers: List[Layer])
```

**Parameters:**
- `layers`: List of `Layer` objects in order from exterior to interior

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

**Note:** When convection coefficients are set, boundary conditions represent air node temperatures rather than surface temperatures.

##### `solve_unsteady_exergy_conduction(T0, Left_BC, Right_BC, T_init, dt)`

Solve unsteady-state exergy conduction problem.

**Parameters:**
- `T0` (np.ndarray): Environment temperature array [°C], shape `(tN,)`
- `Left_BC` (np.ndarray): Left boundary temperature array [°C], shape `(tN,)`
- `Right_BC` (np.ndarray): Right boundary temperature array [°C], shape `(tN,)`
- `T_init` (float): Initial temperature [°C]
- `dt` (float): Time step [s]

**Returns:**
- None (results stored in `self.results['unsteady']`)

**Results Dictionary:**
- `T`: Node temperatures [K], shape `(tN-1, DN)`
- `T_L`: Left surface temperatures [K], shape `(tN-1, DN)`
- `T_R`: Right surface temperatures [K], shape `(tN-1, DN)`
- `q`: Average heat flux [W/m²], shape `(tN-1, DN)`
- `q_in`: Incoming heat flux [W/m²], shape `(tN-1, DN)`
- `q_out`: Outgoing heat flux [W/m²], shape `(tN-1, DN)`
- `T_half`: Half-time node temperatures [K], shape `(tN-1, DN)`
- `T_L_half`: Half-time left surface temperatures [K], shape `(tN-1, DN)`
- `T_R_half`: Half-time right surface temperatures [K], shape `(tN-1, DN)`
- `T0_half`: Half-time environment temperatures [K], shape `(tN-1, 1)`
- `q_half`: Half-time heat flux [W/m²], shape `(tN-1, DN)`
- `CXcR`: Exergy consumption rate [W/m²], shape `(tN-1, DN)`
- `dt`: Time step [s]
- `simulation_type`: 'unsteady'

**Note:** Results arrays have `tN-1` rows because the last time step is eliminated (see `eliminate_last_row` function).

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
- `CXcR`: Exergy consumption rate [W/m²], shape `(tN, DN)`
- `R_L_cumsum`: Cumulative left resistances
- `R_cumsum`: Cumulative resistances
- `simulation_type`: 'pseudo_unsteady'

##### `print_simulation_summary(simulation_type='unsteady')`

Print comprehensive simulation summary.

**Parameters:**
- `simulation_type` (str): Type of simulation ('unsteady' or 'pseudo_unsteady')

**Output includes:**
- Construction information (layers, thickness, nodes, thermal resistance)
- Simulation information (time steps, duration)
- Boundary condition information
- Temperature analysis (ranges, variations)
- Heat flux analysis
- Exergy consumption analysis
- Layer details

##### `get_results(simulation_type='unsteady')`

Get results dictionary for specified simulation type.

**Parameters:**
- `simulation_type` (str): Type of simulation ('unsteady' or 'pseudo_unsteady')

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
- Exergy consumption rate (`CXcR`): [W/m²]

## Notes

### Boundary Conditions

1. **Fixed Temperature Boundaries** (default):
   - When `boundary_layer()` is not called or coefficients are `None`, boundaries represent surface temperatures directly.
   - `h_c_left` and `h_c_right` are set to infinity.

2. **Convection Boundaries**:
   - When convection coefficients are specified, boundary conditions represent air node temperatures.
   - Surface temperatures are calculated considering convection resistance.
   - The relationship: `T_surface = f(T_air, T_node, R_convection, R_construction)`

### Unsteady vs Pseudo-Unsteady Methods

- **Unsteady-State**: Considers thermal mass effects. Temperature changes propagate through the construction over time. Requires initial temperature and time step. More computationally intensive but physically accurate for transient analysis.

- **Pseudo-Unsteady-State**: Assumes steady-state at each time step. No thermal mass effects. Faster computation but less accurate for rapid temperature changes. Suitable for quasi-steady conditions.

### Discretization Requirements

- Layer thickness `L` must be divisible by discretization size `dx`.
- The library automatically calculates the number of nodes: `DN = L / dx`
- Each layer can have different `dx` values.

### Result Storage

Results are stored in two ways:
1. `self.results[simulation_type]`: Dictionary with all results
2. Direct attributes: `self.T`, `self.q`, `self.CXcR`, etc. (for backward compatibility)

## References

The TDMA solver implementation follows:
- Reference: https://doi.org/10.1016/j.ijheatmasstransfer.2017.09.057 [Appendix B - Eq.(B7)]

## License

[Add your license information here]

## Author

Habin Jo (habinjo0608@gmail.com)

