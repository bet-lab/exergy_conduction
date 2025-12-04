"""
Run script to calculate percentage error between unsteady-state and pseudo-unsteady-state 
exergy consumption for different thermal conductivity (k) and volumetric heat capacity (C) values.

This script uses multiprocessing to parallelize the computation across CPU cores.
"""

import numpy as np
import pandas as pd
import math
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import exergy_conduction as exc

# Unit conversion constants
d2h = 24
h2m = 60
h2s = 3600
s2h = 1/3600
m2s = 60  
s2m = 1/60
m2cm = 100
MJ2J = 10**6
J2MJ = 1/10**6
J2kJ = 1/10**3
kJ2J = 10**3

# Time variable
dt = 10  # Time step [s] 
PST = 120  # Pre Simulation Time [h]
EST = 144  # End Simulation Time [h]

Nt = int(EST*h2s/dt)  # Number of time steps 
dt_lst_sec = np.array([dt*i for i in range(Nt+1)])  # Time step list [t1,t2,..., tN]
dt_lst_min = dt_lst_sec*s2m  # Minute
dt_lst_hour = dt_lst_sec*s2h  # Hour

N_PST = int(PST*h2s/dt)  # Number of pre-simulation time steps
N_EST = int(EST*h2s/dt)  # Number of total simulation time steps

# Calculation condition
T_init = 20  # Initial temperature [°C]
# Left boundary condition: sinusoidal temperature variation
LBC = np.array([20 + 10*(math.sin(2*math.pi*n/d2h)) for n in dt_lst_hour])  # [°C]
RBC = np.array([20 for _ in dt_lst_hour])  # Right boundary condition [°C]
T0 = LBC.copy()  # Environment temperature [°C]

# Volumetric Heat capacity [J/m^3K] (x-coordinate)
C_arr = np.linspace(5*10**6, 10**7, 501)
NC = len(C_arr) 

# System thermal conductivity [W/mK] (y-coordinate)
k_arr = np.linspace(0.01, 100, 10000)
Nk = len(k_arr)

# DataFrame to save
x = C_arr
y = k_arr
x_pos, y_pos = np.meshgrid(x, y)

# Output filename
FileName = f"kCError_xlin_ylog.csv"

def run_simulation(kidx):
    """
    Run simulation for a single thermal conductivity value.
    
    Parameters:
    -----------
    kidx : int
        Index of thermal conductivity value in k_arr
        
    Returns:
    --------
    list
        List of tuples (kidx, Cidx, Error) for each C value
    """
    result = []
    
    for Cidx in range(NC):  # Volumetric heat capacity loop
        # Convert volumetric heat capacity C to specific heat capacity c and density rho
        # Assuming density rho = 1000 kg/m^3 (typical for many materials)
        rho = 1000  # Density [kg/m^3]
        c = C_arr[Cidx] / rho  # Specific heat capacity [J/kgK]
        
        # Create Layer using exergy_conduction library
        Layer = exc.Layer(
            L=0.1, 
            dx=0.01,
            k=k_arr[kidx],
            c=c,
            rho=rho
        ) 
        
        # Create Construction
        Construction = exc.Construction([Layer])
        
        # Run unsteady-state exergy conduction simulation
        Construction.solve_unsteady_exergy_conduction(
            T0=T0,
            Left_BC=LBC,
            Right_BC=RBC,
            T_init=T_init,
            dt=dt
        )
        
        # Run pseudo-unsteady-state exergy conduction simulation
        Construction.solve_pseudo_unsteady_exergy_conduction(
            T0=T0,
            Left_BC=LBC,
            Right_BC=RBC
        )
        
        # Get unsteady-state exergy consumption rate [W/m^2]
        U_CXcR = Construction.results['unsteady']['CXcR']
        
        # Extract data after pre-simulation period
        U_CXcR = U_CXcR[N_PST:, :]
        
        # Spatially integrated exergy consumption rate [W/m^2]
        U_XcR = np.sum(U_CXcR, axis=1)
        
        # Time integrated exergy consumption [J/m^2]
        U_Xc = np.sum(U_XcR) * dt
        
        # Get pseudo-unsteady-state exergy consumption rate [W/m^2]
        D_CXcR = Construction.results['pseudo_unsteady']['CXcR']
        
        # Extract data after pre-simulation period (pseudo-unsteady uses same time steps)
        D_CXcR = D_CXcR[N_PST:N_EST, :]
        
        # Spatially integrated exergy consumption rate [W/m^2]
        D_XcR = np.sum(D_CXcR, axis=1)
        
        # Time integrated exergy consumption [J/m^2]
        D_Xc = np.sum(D_XcR) * dt
        
        # Calculate percentage error
        Error = abs((U_Xc - D_Xc) / U_Xc) * 100  # Exergy consumption percentage error
        
        result.append((kidx, Cidx, Error))
    
    return result

# Parallel processing
if __name__ == '__main__':
    # Get number of CPU cores
    num_cores = cpu_count()
    
    # Number of parallel tasks (one per k value)
    work_count = Nk
    
    # Create process pool with all available CPU cores
    with Pool(processes=num_cores) as pool:
        results = list(tqdm(pool.imap(run_simulation, range(work_count)), total=work_count))
    
    # Aggregate results
    PercentageError = np.zeros((Nk, NC))
    for result in results:
        for kidx, Cidx, error in result:
            PercentageError[kidx, Cidx] = error
    
    # Save results to CSV file
    pd.DataFrame(PercentageError).to_csv(FileName, index=False)
