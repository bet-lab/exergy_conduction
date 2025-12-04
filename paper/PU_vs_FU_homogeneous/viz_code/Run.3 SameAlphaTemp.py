"""
Run script to calculate temperature and exergy consumption rate for systems with 
the same thermal diffusivity but different thermal conductivity and volumetric heat capacity.

This script generates temperature and exergy consumption rate data for two cases:
- Case 1: k=1 W/mK, C=1 MJ/m^3K
- Case 2: k=4 W/mK, C=4 MJ/m^3K

Both cases have the same thermal diffusivity alpha = k/C = 1e-6 m^2/s.
"""

import numpy as np
import pandas as pd
import math
from tqdm import tqdm
import exergy_conduction as exc

# Unit conversion constants
d2h = 24
h2m = 60
h2s = 3600
s2h = 1/3600
m2s = 60  
s2m = 1/60
m2cm = 100

# Time variable
dt = 10  # Time step [s] 
PST = 120  # Pre Simulation Time [h]
EST = 144  # End Simulation Time [h]

Nt = int(EST*h2s/dt)  # Number of time steps [-]
dt_lst_sec = np.array([dt*i for i in range(Nt+1)])  # Time step list [t1,t2,..., tN]
dt_lst_min = dt_lst_sec*s2m  # Minute
dt_lst_hour = dt_lst_sec*s2h  # Hour

N_PST = int(PST*h2s/dt)  # Number of pre-simulation time steps
N_EST = int(EST*h2s/dt)  # Number of total simulation time steps

# Calculation condition
T_init = 20  # Initial temperature [°C]
# Left boundary condition: sinusoidal temperature variation
LBC, RBC = np.zeros((Nt+1,1)), np.zeros((Nt+1,1))  # Left and right boundary conditions
LBC[:,0] = np.array([20 + 10*(math.sin(2*math.pi*n/d2h)) for n in dt_lst_hour])  # Left boundary condition [°C]
RBC[:,0] = np.array([20 for _ in dt_lst_hour])  # Right boundary condition [°C]
T0 = LBC.copy()  # Environment temperature [°C]

# Set system (Same alpha, different k and C)
L = 0.2  # Length [m]
dx = 0.01  # Spatial discretization [m]

# Case 1: k=1 W/mK, C=1 MJ/m^3K
k1 = 1  # Thermal conductivity [W/mK]
C1 = 10**6  # Volumetric heat capacity [J/m^3K]

# Case 2: k=4 W/mK, C=4 MJ/m^3K
k2 = 4  # Thermal conductivity [W/mK]
C2 = 4*10**6  # Volumetric heat capacity [J/m^3K]

k_arr = np.array([k1, k2])  # Thermal conductivity array [W/mK]
Nk = len(k_arr)  # Number of thermal conductivity values [-]

C_arr = np.array([C1, C2])  # Volumetric heat capacity array [J/m^3K]
NC = len(C_arr)  # Number of volumetric heat capacity values [-]

# Run simulation
for idx in tqdm(range(2)): 
    # Convert volumetric heat capacity C to specific heat capacity c and density rho
    # Assuming density rho = 1000 kg/m^3 (typical for many materials)
    rho = 1000  # Density [kg/m^3]
    c = C_arr[idx] / rho  # Specific heat capacity [J/kgK]
    
    # Create Layer using exergy_conduction library
    # Convert volumetric heat capacity C to specific heat capacity c and density rho
    # Assuming density rho = 1000 kg/m^3 (typical for many materials)
    Layer = exc.Layer(
        L=L, 
        dx=dx,
        k=k_arr[idx], 
        c=c,
        rho=rho
    ) 
    
    # Create Construction
    Construction = exc.Construction([Layer])
    
    # Run unsteady-state exergy conduction simulation
    Construction.solve_unsteady_exergy_conduction(
        T0=T0[:,0],  # Environment temperature [°C]
        Left_BC=LBC[:,0],
        Right_BC=RBC[:,0],
        T_init=T_init,
        dt=dt
    )
    
    # Get temperature results [K]
    T = Construction.results['unsteady']['T']
    
    # Get exergy consumption rate [W/m^2]
    U_CXcR = Construction.results['unsteady']['CXcR']
    
    # Extract data after pre-simulation period
    T = T[N_PST:, :]
    U_CXcR = U_CXcR[N_PST:, :]
    
    # Save the results
    savedir = "../Data"
    filename = f"Run3.SameAlpha"
    
    # Save temperature data [K]
    T_df = pd.DataFrame(T)
    T_df.to_csv(f"{savedir}/{filename}_T{idx+1}.csv", index=False)
    
    # Save exergy consumption rate data [W/m^2]
    U_CXcR_df = pd.DataFrame(U_CXcR)
    U_CXcR_df.to_csv(f"{savedir}/{filename}_U_CXcR{idx+1}.csv", index=False)
