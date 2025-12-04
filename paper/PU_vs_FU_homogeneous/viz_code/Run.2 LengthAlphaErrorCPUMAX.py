"""
Run script to calculate percentage error between unsteady-state and pseudo-unsteady-state 
exergy consumption for different system lengths (L) and thermal diffusivity (alpha) values.

This script uses multiprocessing to parallelize the computation across CPU cores.
It fixes thermal conductivity k=1 W/mK and varies thermal diffusivity by adjusting
volumetric heat capacity C = k/alpha.
"""

import numpy as np
import pandas as pd
import math
import multiprocessing
from tqdm import tqdm
import exergy_conduction as exc

# File path
file_path = "../Data/"
file_name = "kCErr.csv"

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

Nt = int(EST*h2s/dt+1)  # Number of time steps 
dt_lst_sec = np.array([dt*i for i in range(Nt)])  # Time step list [t1,t2,..., tN]
dt_lst_min = dt_lst_sec*s2m  # Minute
dt_lst_hour = dt_lst_sec*s2h  # Hour

N_PST = int(PST*h2s/dt)  # Number of pre-simulation time steps
N_EST = int(EST*h2s/dt)  # Number of total simulation time steps

# Calculation condition
T_init = 20  # Initial temperature [°C]
# Left boundary condition: sinusoidal temperature variation
LBC = np.array([20 + 10*(math.sin(2*math.pi*n/d2h)) for n in dt_lst_hour])  # [°C]
RBC = np.array([20 for _ in dt_lst_hour])  # Right boundary condition [°C]

# System thermal diffusivity [m^2/s] 
min_alp = 0.1e-6 
max_alp = 5.0e-6 
int_alp = 0.05e-6
alp_arr = np.arange(min_alp, max_alp, int_alp)  # Thermal diffusivity
alp_arr = np.around(alp_arr, 8)
Nalp = len(alp_arr)

# System thermal conductivity [W/mK] (fixed)
k_val = 1  # Thermal conductivity [W/mK]
k_arr = np.array([k_val for _ in range(Nalp)]) 
C_arr = k_arr/alp_arr  # Volumetric heat capacity [J/m^3K]
C_arr = np.around(C_arr, 1)
NC = len(C_arr)  # Number of thermal conductivity values

# System length [m]
min_L = 0.01  # Minimum length [m]
max_L = 0.5  # Maximum length [m]
L_int = 0.005  # Length interval [m]
del_x = 0.005  # Spatial discretization [m]
L_arr = np.arange(min_L, max_L+L_int, L_int)
NL = len(L_arr)

# Data saving matrix
x = L_arr
y = alp_arr
x_pos, y_pos = np.meshgrid(x, y)
XcErr = np.zeros((Nalp, NL))

# Check before run
output_template = "{:<25}:{:>25} {:>7}"  # 25 spaces to the left, 10 spaces to the right
print(output_template.format("k", f'{k_val}', "[W/mK]"))  # check k
print(output_template.format("C", f'[{C_arr[0]}, {C_arr[-1]}]', "[J/m3K]"))  # check C
print(output_template.format("alp", f'[{alp_arr[0]}, {alp_arr[-1]}]', '[m2/s]'))  # check array
print(output_template.format("L", f'[{L_arr[0]}, {L_arr[-1]}]', '[m]'))  # check array
print(output_template.format("dx", f'{del_x}', '[m]'))  # check dx
print(output_template.format("Time step", f'{dt}', '[s]'))  # check time step
print(output_template.format("Calculation period", f'[{PST}, {EST}]', '[h]'))  # check total simulation time
print(output_template.format("Number of time steps", f'{Nt}', '[-]'))  # check number of time steps

def run_simulation(alp_idx):
    """
    Run simulation for a single thermal diffusivity value.
    
    Parameters:
    -----------
    alp_idx : int
        Index of thermal diffusivity value in alp_arr
        
    Returns:
    --------
    list
        List of error values for each L value
    """
    results = []
    
    for Lidx in range(NL):  # System length loop
        # Convert volumetric heat capacity C to specific heat capacity c and density rho
        # Assuming density rho = 1000 kg/m^3 (typical for many materials)
        rho = 1000  # Density [kg/m^3]
        c = C_arr[alp_idx] / rho  # Specific heat capacity [J/kgK]
        
        # Create Layer using exergy_conduction library
        Layer = exc.Layer(
            L=L_arr[Lidx], 
            dx=del_x,
            k=k_arr[alp_idx], 
            c=c,
            rho=rho
        ) 
        
        # Create Construction
        Construction = exc.Construction([Layer])
        
        # Run unsteady-state exergy conduction simulation
        Construction.solve_unsteady_exergy_conduction(
            T0=LBC,  # Environment temperature [°C]
            Left_BC=LBC,
            Right_BC=RBC,
            T_init=T_init,
            dt=dt
        )
        
        # Run pseudo-unsteady-state exergy conduction simulation
        Construction.solve_pseudo_unsteady_exergy_conduction(
            T0=LBC,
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
        Err = np.abs((U_Xc - D_Xc) / U_Xc) * 100  # Exergy consumption percentage error
        XcErr[alp_idx, Lidx] = Err
        
        results.append(XcErr[alp_idx, Lidx])
    
    return results

if __name__ == '__main__':
    # Set number of parallel processes (85% of CPU cores)
    num_processes = int(multiprocessing.cpu_count() * 0.85)
    
    # Create multiprocessing pool
    pool = multiprocessing.Pool(processes=num_processes)
    
    # Run simulation for each alpha value in parallel
    results = list(tqdm(pool.imap(run_simulation, range(Nalp)), total=Nalp))
    
    # Close multiprocessing pool
    pool.close()
    pool.join()
    
    # Process results
    for alp_idx, result in enumerate(results):
        for Lidx, value in enumerate(result):
            XcErr[alp_idx, Lidx] = value
    
    # Save results to CSV file
    pd.DataFrame(XcErr).to_csv(file_name, index=False)
