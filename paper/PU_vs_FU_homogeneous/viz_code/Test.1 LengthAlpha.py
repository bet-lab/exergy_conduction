import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from tqdm import tqdm
from construction import SetLayer, SetConstruction






# File path
file_path = "../Data/"
file_name = "kCErr.csv"





# Function
def D2K(Degree): #Degree to Kelvin
    Kelvin = Degree + 273.15
    return Kelvin
def K2D(Kelvin): #Kelvin to Degree
    Degree = Kelvin - 273.15
    return Degree
def arr2df(arr): # Array to DataFrame
    df = pd.DataFrame(arr)
    return df
def cm2in(cm): # cm to inch
    inch = cm/2.54
    return inch

def half_time_vector(vec):
    half_time_vec = (vec[:-1]+vec[1:])/2
    return half_time_vec

def half_time_matrix(mat,axis):
    if axis == 0:
        half_time_mat = (mat[:-1,:]+mat[1:,:])/2
        return half_time_mat
    elif axis == 1:
        half_time_mat = (mat[:,:-1]+mat[:,1:])/2
        return half_time_mat

def TDMA(Construction, T, T_L, T_R, t):
    N = Construction.N
    dx, dx_L, dx_R = Construction.dx()
    K, K_L, K_R = Construction.K()
    C = Construction.C()
    a_list = [-t*K_L[i] for i in range(N)]
    b_list = [2*dx[i]*C[i]+t*K_L[i]+t*K_R[i] for i in range(N)]
    c_list = [-t*K_R[i] for i in range(N)]

    # Set A matrix
    A = np.zeros((N, N))
    np.fill_diagonal(A[1:], a_list[1:])
    np.fill_diagonal(A[:], b_list[:])
    np.fill_diagonal(A[:, 1:], c_list[:-1])
    A_inv = np.linalg.inv(A)

    # Set B matrix
    B = []
    for i in range(1,N-1):
        B.append([t*K_L[i]*T[i-1]+(2*dx[i]*C[i]-t*K_L[i]-t*K_R[i])*T[i]+t*K_R[i]*T[i+1]])
    B.insert(0,[2*t*K_L[0]*T_L[0]+(2*dx[0]*C[0]-t*K_L[0]-t*K_R[0])*T[0]+t*K_R[0]*T[1]])
    B.append([t*K_L[N-1]*T[N-2]+(2*dx[N-1]*C[N-1]-t*K_L[N-1]-t*K_R[N-1])*T[N-1]+2*t*K_R[N-1]*T_R[N-1]])
    
    # Calculate next time step temperature
    T_new = [np.dot(A_inv, B)[i,0] for i in range(N)]
    return np.array(T_new)






# ConstatN

# Unit change 
d2h = 24
h2m = 60
h2s = 3600
s2h = 1/3600
m2s = 60  
s2m = 1/60
m2cm = 100


# Time variable
dt = 10 #[s] 
PST = 120 #PS:Pre Simulation[h]
EST = 144 #TS:Total Simulation[h]

tN = int(EST*h2s/dt+1) # Number of time steps 
dt_lst_sec = np.array([dt*i for i in range(tN)]) #time step list [t1,t2,..., tN]
dt_lst_min = dt_lst_sec*s2m; #minute
dt_lst_hour = dt_lst_sec*s2h; #hour

N_PST = int(PST*h2s/dt) # Number of pre-simulation time steps
N_EST = int(EST*h2s/dt) # Number of total simulation time steps


# Calculation condition
T_init = D2K(20) 
LBC = np.array([(D2K(20 + 10*(math.sin(2*math.pi*n/d2h)))) for n in dt_lst_hour])
RBC = np.array([(D2K(20)) for _ in dt_lst_hour])


# System thermal diffusivity [m^2/s] 
min_alp = 0.1e-6 
max_alp = 5.0e-6 
int_alp = 0.1e-6
alp_arr = np.arange(min_alp,max_alp,int_alp) #Thermal diffusivity
Nalp = len(alp_arr)


# System thermal conductivity [W/mK]
k_val = 1 # Thermal conductivity [W/mK]
k_arr = np.array([k_val for _ in range(Nalp)]) 
C_arr = k_arr/alp_arr # Volumetric heat capacity
NC = len(C_arr) #Number of thermal conductivity

# System length [m]
min_L = 0.02 #Minimum length[m]
max_L = 0.5 #Maximum length[m]
L_int = 0.01 #int length[m]
del_x = 0.01 
L_arr = np.arange(min_L,max_L+L_int,L_int)
L_arr = np.round(L_arr,2)
NL = len(L_arr)


# Data saving matrix
x = L_arr
y = alp_arr
x_pos, y_pos = np.meshgrid(x, y)
XcErr = np.zeros((Nalp,NL))


# Check befor run
output_template = "{:<25}:{:>25} {:>7}" # 25 spaces to the left, 10 spaces to the right
# print(output_template.format("k",f'{k_val}',"[W/mK]")) # check k
# print(output_template.format("C",f'[{round(C_arr[0])}, {round(C_arr[-1])}]',"[J/m3K]"))# check C
# print(output_template.format("alp",f'[{round(alp_arr[0],8)}, {round(alp_arr[-1],8)}]','[m2/s]')) # check array
# print(output_template.format("L",f'[{round(L_arr[0],2)}, {round(L_arr[-1],2)}]', '[m]')) # check array
print(output_template.format("dx",f'{del_x}', '[m]')) # check dx
print(output_template.format("Time step",f'{dt}', '[s]')) # check time step
# print(output_template.format("Calculation period",f'[{PST}, {EST}]', '[h]')) # check total simulation time
# print(output_template.format("Number of time steps",f'{tN}', '[-]')) # check number of time steps

Errlst = []

# for i in range(50):
alp = 7e-7
C_val = 1/alp
# Define system
Layer = SetLayer(L=0.32, 
                dx=del_x,
                k=1, 
                C=C_val,
) 

Construction = SetConstruction(Layer)
N = Construction.N #Number of nodes

# Define system parameters
K, K_L, K_R = Construction.K()
dx, dx_L, dx_R = Construction.dx()
C = Construction.C()
K_tot = Construction.K_tot()
R_tot = Construction.R_tot()


# Base vector and matrix 
Vector = np.array([None for _ in range(tN)])
Matrix = np.full((tN, N), None).astype(float)

T_L, T, T_R = Matrix.copy(), Matrix.copy(), Matrix.copy() #Temperature
q_in, q, q_out = Matrix.copy(), Matrix.copy(), Matrix.copy() #Heatflux


# Initial Temperature, boundary condition
T_init = D2K(20) 
T, T_L, T_R = Matrix.copy(), Matrix.copy(), Matrix.copy()
T[0,:], T_L[0,:], T_R[0,:] = T_init, T_init, T_init

T_L[:,0] = LBC[:]
T_R[:,N-1] = RBC[:]
T0 = T_L[:,0].copy()
T0 = T0.reshape(len(T0),1)

q_in[0,:], q[0,:], q_out[0,:] = 0, 0, 0


# TDMA
for n in range(tN-1):

    # Temperature
    T[n+1,:] = TDMA(Construction, T[n,:], T_L[n,:], T_R[n,:], dt) #Calculate next time step temperature
    T_L[n+1,1:] = T[n+1,:-1] + (T[n+1,1:] - T[n+1,:-1]) * (dx[:-1] / (dx[:-1] + dx[1:]))
    T_R[n+1,:-1] = T[n+1,:-1] + (T[n+1,1:] - T[n+1,:-1]) * (dx[:-1] / (dx[:-1] + dx[1:]))

    # Heatflux
    q_in[n+1,1:] = K_L[1:]*(T[n+1,:-1] - T[n+1,1:])
    q_in[n+1,0] = K_L[0]*(T_L[n+1,0] - T[n+1,0])
    q_out[n+1,:-1] = K_R[:-1]*(T[n+1,:-1] - T[n+1,1:])
    q_out[n+1,-1] = K_R[-1]*(T[n+1,-1] - T_R[n+1,-1])
    q[n+1,:] = (q_in[n+1,:] + q_out[n+1,:])/2


# # Check the shape of arrays
# print("Shape of arrays:")
# print("T_L shape:", T_L.shape)
# print("T shape:", T.shape)
# print("T_R shape:", T_R.shape)
# print("q_in shape:", q_in.shape)
# print("q shape:", q.shape)
# print("q_out shape:", q_out.shape)
# print("T_L_hf shape:", T_L_hf.shape)
# print("T_hf shape:", T_hf.shape)
# print("T_R_hf shape:", T_R_hf.shape)
# print("T0_hf shape:", T0_hf.shape)
# print("q_in_hf shape:", q_in_hf.shape)
# print("q_hf shape:", q_hf.shape)
# print("q_out_hf shape:", q_out_hf.shape)
# print("q_tot shape:", q_tot.shape)
# print("T_0:", T0.shape)

# Define half time step values
T_L_hf = half_time_matrix(T_L, axis=0)
T_hf = half_time_matrix(T, axis=0)
T_R_hf = half_time_matrix(T_R, axis=0)

T0_hf = half_time_matrix(T0,axis=0)

q_in_hf = half_time_matrix(q_in, axis=0)
q_hf = half_time_matrix(q, axis=0)
q_out_hf = half_time_matrix(q_out, axis=0)


# Define unsteady-state exergy values (Unsteady-state)
# U_CXifR = q_in_hf*(1-(T0_hf/T_L_hf)) #Exergy inflow R
# U_CXstR = dx*C*(1-T0_hf/T_hf)*((T[1:tN+1,:]-T[0:tN,:])/dt) #Exergy stored R
# U_CXofR = q_out_hf*(1-T0_hf/T_R_hf) #Exergy outflow Rate
# U_CXst = C*dx*((T-T0)-T0*np.log(T/T0)) #Stored exergy in Cell


# Define steady-state exergy values (Dynamic)
q_tot = K_tot*(T_L[:,0] - T_R[:,N-1]) #Total heat flux 
D_XcR  = R_tot*(q_tot**2/(T_L[:,0]*T_R[:,N-1]))*T0[:,0] #Exergy consumption R
D_XcR = D_XcR[N_PST:]
len(D_XcR)
D_Xc = np.sum(D_XcR,axis=0)*dt #Time integrated exergy consumption
# D_XifR  = (1-(T0/LBC))*q_tot #Exergy inflow R
# D_XofR = (1-(T0/RBC))*q_tot #Exergy outflow R


# Exergy
U_CXcR= (1/K)*(T0_hf*(q_hf/T_hf)**2) #Exergy consumption R
U_CXcR = U_CXcR[N_PST:,:]
len(U_CXcR)
U_XcR = np.sum(U_CXcR,axis=1) #Spacially integrated exergy consumption
U_Xc = np.sum(U_XcR,axis=0)*dt #Time integrated exergy consumption
# U_CXifR = U_CXifR[N_PST:,:] 
# U_CXstR = U_CXstR[N_PST:,:]
# U_CXofR = U_CXofR[N_PST:,:]
# U_CXst = U_CXst[N_PST:,:]

# D_XifR = D_XifR[N_PST:N_EST-1]
# D_XofR = D_XofR[N_PST:N_EST-1]


# PercetNage Err
Err = np.abs((U_Xc-D_Xc)/U_Xc)*100 #Exergy consumption percetNage Err
print(f"Alp = {alp} Err = {Err}, U_Xc = {U_Xc}, D_Xc = {D_Xc}")
Errlst.append(Err)

print(Errlst)