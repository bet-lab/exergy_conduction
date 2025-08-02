#%%
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List
from dataclasses import dataclass
import math
import constant as c 

#%%
### 1. Helper Functions

def C2K(temp_C: float) -> float:
    return temp_C + 273.15

def K2C(temp_K: float) -> float:
    return temp_K - 273.15

## 1.3 Array and DataFrame Conversion Functions
def arr2df(arr: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(arr)

def df2arr(df: pd.DataFrame) -> np.ndarray:
    return df.values

def calculate_midpoint_matrix(mat: np.ndarray, axis: int) -> np.ndarray:
    """
    주어진 행렬의 인접한 행 또는 열 사이의 중간값을 계산합니다.

    이 함수는 입력 행렬의 연속된 두 요소 사이의 평균값을 계산하여 
    새로운 행렬을 반환합니다. axis 매개변수에 따라 행 방향 또는 
    열 방향으로 중간값을 계산할 수 있습니다.
    
    엑서지 전도 모델에서 타임스탭의 중간값을 계산하거나 노드간 표면온도를 추출할 때

    Parameters:
    -----------
    mat : np.ndarray
        입력 행렬
    axis : int
        중간값 계산 방향 
        - 0: 행(row) 방향으로 계산
        - 1: 열(column) 방향으로 계산

    Returns:
    --------
    np.ndarray
        중간값이 계산된 행렬

    Raises:
    -------
    ValueError
        axis가 0 또는 1이 아닌 경우 발생

    Examples:
    ---------
    >>> import numpy as np
    >>> mat = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    >>> get_half_time(mat, axis=0)
    array([[2.5, 3.5, 4.5],
           [5.5, 6.5, 7.5]])
    """
    
    if axis == 0:
        return (mat[:-1, :] + mat[1:, :]) / 2
    elif axis == 1:
        return (mat[:, :-1] + mat[:, 1:]) / 2
    else:
        raise ValueError("Axis must be 0 or 1")

def half_time(mat,axis):
    if mat.ndim == 1:
        half_time_mat = (mat[:-1]+mat[1:])/2

    if mat.ndim == 2:
        if axis == 0:
            half_time_mat = (mat[:-1,:]+mat[1:,:])/2
            return half_time_mat
        elif axis == 1:
            half_time_mat = (mat[:,:-1]+mat[:,1:])/2

    return half_time_mat
    
#%%
@dataclass
class Layer:
    L: float  # Length [m]
    dx: float # dx [m]
    k: float  # Thermal conductivity [W/mK]
    c: float  # Specific heat capacity [J/kgK]
    rho: float # Density [kg/m3]

    def __post_init__(self):
        # Check if L is divisible by dx
        if not np.isclose(self.L % self.dx, 0, atol=1e-8):
            raise ValueError(f"L ({self.L}) must be divisible by dx ({self.dx}) without remainder.")
        
        # Number of discretization
        self.DN = round(self.L / self.dx)  # Number of discretization [-]
        
        # Thermal properties of the layer
        self.C = self.c * self.rho  # Volumetric heat capacity [J/m3K]
        self.R = self.dx / self.k  # Thermal resistance [m2K/W]
        self.K = self.k / self.dx  # Thermal conductance # [W/m2K]
        self.alpha = self.k / self.C  # Thermal diffusivity [m2/s]

## 2.5 Building Structure Class
@dataclass
class Construction:

    layers: List[Layer]

    # Methods to calculate thermal properties of the structure
    def __post_init__(self):
               
        # Calculate physical properties of the layers
        self.layer_discretization_counts_list = [layer.DN for layer in self.layers]
        self.layer_num = len(self.layers)
        self.DN = sum(self.layer_discretization_counts_list)
        self.thick = sum(layer.L for layer in self.layers)

        # Specific heat capacity [J/kgK]
        self.c = np.repeat([layer.c for layer in self.layers], self.layer_discretization_counts_list)
        
        # Volumetric heat capacity [J/m3K]
        self.C = np.repeat([layer.C for layer in self.layers], self.layer_discretization_counts_list)
        
        # Density [kg/m3]
        self.rho = np.repeat([layer.rho for layer in self.layers], self.layer_discretization_counts_list)

        # Cell size and distance between node [m]
        self.dx = np.repeat([layer.dx for layer in self.layers], self.layer_discretization_counts_list)
        self.dx_L = np.array([self.dx[0]/2] + [(self.dx[i-1] + self.dx[i])/2 for i in range(1, self.DN)])
        self.dx_R = np.array([(self.dx[i] + self.dx[i+1])/2 for i in range(self.DN-1)] + [self.dx[-1]/2])
        
        # Thermal resistance [m2K/W]
        self.R = np.repeat([layer.R for layer in self.layers], self.layer_discretization_counts_list)
        self.R_L = np.array([self.R[0]/2] + [(self.R[i-1] + self.R[i])/2 for i in range(1, self.DN)])
        self.R_R = np.array([(self.R[i] + self.R[i+1])/2 for i in range(self.DN-1)] + [self.R[-1]/2])
        
        # Themal conductance [W/m2K]
        self.K = 1 / self.R
        self.K_L = 1 / self.R_L
        self.K_R = 1 / self.R_R

        # Total thermal properties
        self.R_tot = np.sum(self.R)
        self.K_tot = 1 / self.R_tot

        # Overall heat transfer coefficient [W/m2K]
        self.h_c_left = np.inf  # Default value for left convection heat transfer coefficient
        self.h_c_right = np.inf  # Default value for right convection heat transfer coefficient

        # Thermal resistance of the convection layer [m2K/W]
        self.R_c_left = 1 / self.h_c_left
        self.R_c_right = 1 / self.h_c_right

        # Calculate node center positions from left surface [m]
        self.node_pos_arr = np.array([np.cumsum(self.dx)[i] - self.dx[i]/2 for i in range(self.DN)])*c.m2cm
        self.cell_surf_pos_arr = np.array([0] + [np.cumsum(self.dx)[i] for i in range(self.DN)])*c.m2cm
        
    def boundary_layer(self, h_c_left=None, h_c_right=None):
        """
        양 경계조건의 대류 열전달 계수를 설정하는 메서드입니다.
        기본적으로 None으로 설정되어 있으며, 대류열전달 계수를 정의할 경우 추가적인 열용량이 없는 공기층 레이어를 추가로 고려합니다.
        
        또한 경계조건이 대류열전달계수를 포함한 공기온도 노드로 변경됩니다. 예를 들어, 좌측 경계조건이 더이상 Construction의 좌측 표면이 아닌 좌측 표면과 맞닿은 공기의 온도 노드가 됩니다.
        
        Parameters:
        -----------
        h_c_left : float, optional
            왼쪽 경계의 대류 열전달 계수 (W/m2K). None일 경우 무한대로 설정되어, 공기 노드의 온도변화가 맞닿은 표면온도와 동일하게 설정됨
        h_c_right : float, optional
            오른쪽 경계의 대류 열전달 계수 (W/m2K). None일 경우 무한대로 설정되어, 공기 노드의 온도변화가 맞닿은 표면온도와 동일하게 설정됨
        """
        self.h_c_left = h_c_left if h_c_left is not None else np.inf
        self.h_c_right = h_c_right if h_c_right is not None else np.inf
        
        # 대류 열전달 계수가 None일 때 열저항을 무한대로 설정 (단열 조건)
        self.R_c_left = 1 / self.h_c_left
        self.R_c_right = 1 / self.h_c_right

    def TDMA(self, T: np.ndarray, Left_BC: float, Right_BC: float, dt: float) -> np.ndarray:
        """
        TDMA (Tri-Diagonal Matrix Algorithm)를 사용하여 온도를 업데이트합니다.
        
        Reference: https://doi.org/10.1016/j.ijheatmasstransfer.2017.09.057 [Appendix B - Eq.(B7)]
        
        만약 boundary condition이 None이 아닌 경우, 각각 추가된 최좌측, 최우측 열저항에 종합 열저항을 추가하여 계산하고 이를 바탕으로 TDMA 알고리즘을 적용함.
        
        즉, 대류 경계층을 boundary layer 함수를 통해 지정한 경우 Construction의 표면온도를 계산할 때, 정상상태를 가정하에 경계층 열저항을 고려하여 표면온도를 다시 구해줘야함
        
        Parameters:
        -----------
        T : np.ndarray

            - 현재 시간 단계의 각 construction의 내부 노드 온도 array
        Left_BC : float
            - unit [K]
            - 왼쪽 경계 온도 array (좌측 boundary layer를 None로 지정한 경우, Construction의 좌측 표면 온도, None이 아닌 경우, 좌측 boundary layer(공기층)의 온도)
        Right_BC : float
            - unit [K]
            - 오른쪽 경계 온도 array (우측 boundary layer를 None로 지정한 경우, Construction의 우측 표면 온도, None이 아닌 경우, 우측 boundary layer(공기층)의 온도)
        dt : float
            시간 간격

        Returns:
        --------
        np.ndarray
            다음 시간 단계의 온도 배열
        """
        
        N = self.DN
        dx = self.dx
        C = self.C
        
        R_L_eff = self.R_L.copy(); R_L_eff[0] += self.R_c_left
        R_R_eff = self.R_R.copy(); R_R_eff[-1] += self.R_c_right

        a_list = -dt * (1/R_L_eff)
        b_list = 2 * dx * C + dt * (1/R_L_eff + 1/R_R_eff)
        c_list = -dt * (1/R_R_eff)

        A = np.zeros((N, N))
        np.fill_diagonal(A[1:], a_list[1:])
        np.fill_diagonal(A, b_list)
        np.fill_diagonal(A[:, 1:], c_list[:-1])
        A_inv = np.linalg.inv(A)

        B = np.zeros((N, 1))
        B[0,0]    = 2 * dt * (1/R_L_eff[0]) * Left_BC + (2 * dx[0] * C[0] - dt * (1/R_L_eff[0]) - dt * self.K_R[0]) * T[0] + dt * self.K_R[0] * T[1]
        B[1:-1,0] = dt * self.K_L[1:-1] * T[:-2] + (2 * dx[1:-1] * C[1:-1] - dt * self.K_L[1:-1] - dt * self.K_R[1:-1]) * T[1:-1] + dt * self.K_R[1:-1] * T[2:]
        B[-1,0]   = dt * self.K_L[-1] * T[-2] + (2 * dx[-1] * C[-1] - dt * self.K_L[-1] - dt * (1/R_R_eff[-1])) * T[-1] + 2 * dt * (1/R_R_eff[-1]) * Right_BC

        T_new = np.dot(A_inv, B).flatten() # Flatten the result to 1D array
        return T_new

    def solve_unsteady_exergy_conduction(self, T0: np.ndarray, Left_BC: np.ndarray, Right_BC: np.ndarray, T_init: float, dt: float):
        """
        1차원 열전도 문제를 해결하는 메서드입니다.

        Parameters:
        -----------
        T0 : np.ndarray
            - unit [°C]
            - 외기 온도(환경 온도) 배열
        Left_BC : np.ndarray
            - unit [°C]
            - 왼쪽 경계 온도 배열
        Right_BC : np.ndarray
            - unit [°C]
            - 오른쪽 경계 온도 배열
        T_init : float
            - unit [°C]
            - 초기 온도
        dt : float
            - unit [s]
            - 시간 간격

        Returns:
        --------
        np.ndarray, np.ndarray
            각 시간 단계에서의 온도 배열과 엑서지 전도 배열
        """
        
        # unit conversion
        Left_BC  = C2K(Left_BC)
        Right_BC = C2K(Right_BC)
        T0       = C2K(T0)
        T_init   = C2K(T_init)
        
        # Check if Left_BC and Right_BC have the same length
        if len(Left_BC) != len(Right_BC):
            raise ValueError("Left_BC and Right_BC must have the same length.")
        
        tN = len(Left_BC)  # Number of time steps

        # Initialize temperature array with initial temperature
        self.T, self.T_L, self.T_R = np.full((tN, self.DN), T_init), np.full((tN, self.DN), T_init), np.full((tN, self.DN), T_init)
        self.T[0,:], self.T_L[0,:], self.T_R[0,:] = T_init, T_init, T_init
        
        # Initialize heat flux arrays
        self.q_in = np.zeros((tN, self.DN))
        self.q_out = np.zeros((tN, self.DN))
        self.q = np.zeros((tN, self.DN))
        self.q_in[0,:], self.q_out[0,:], self.q[0,:] = 0, 0, 0 
        
        # Time-stepping loop
        for n in tqdm(range(tN-1)): 
            
            # Update center node temperature using TDMA
            self.T[n+1,:] = self.TDMA(self.T[n,:], Left_BC[n], Right_BC[n], dt)

            # 정상상태 가정에 의한 Construction의 표면온도 계산 ######################################################################################################################
            ''' 
            경계층 조건이 있는 경우
            - Left_BC와 Right_BC는 각각 좌측, 우측 공기 노드 온도가 되고
            - '공기 노드와 맞닿은 표면 노드 사이의 열류 = 공기 노드와 맞닿은 첫번째 셀의 중심 노드의 열류'의 관계에 의해 방정식이 정의됨
            
            경계층 조건이 없는 경우
            - Left_BC와 Right_BC는 Construction의 좌측, 우측 표면온도가됨
            - 따라서 (1 - R_c_left/(R_c_left + self.R_L[0])), (1 - R_c_right/(R_c_right + self.R_R[-1]))는 각각 1이되기 때문에
            - 각 방정식은 T_L[n+1,0] = (Left_BC[n+1] - self.T[n+1,0]) + self.T[n+1,0]는 0, T_R[n+1,-1] = (Right_BC[n+1] - self.T[n+1,-1]) + self.T[n+1,-1]는 0이 되어 T_L[n+1,0] = Left_BC, T_R[n+1,-1] = Right_BC.
            '''
            # self.T_L[n+1,0]  = (1 - self.R_c_left/(self.R_c_left + self.R_L[0])) * (Left_BC[n+1] - self.T[n+1,0]) + self.T[n+1,0] # Left surface temperature of construction
            # self.T_R[n+1,-1] = (1 - self.R_c_right/(self.R_c_right + self.R_R[-1])) * (Right_BC[n+1] - self.T[n+1,-1]) + self.T[n+1,-1] # Right surface temperature of construction
            self.T_L[n+1,0]  = (self.T[n+1,0] + (self.R_L[0]/self.R_c_left) * Left_BC[n+1]) / (1 + self.R_L[0]/self.R_c_left) # Left surface temperature of construction
            self.T_R[n+1,-1] = (Right_BC[n+1] + (self.R_c_right/self.R_R[-1]) * self.T[n+1,-1]) / (1 + self.R_c_right/self.R_R[-1]) # Right surface temperature of construction
            ####################################################################################################################################################################


            # 정상상태 가정을 통한 셀 표면 온도 계산 ######################################################################################################################
            '''
            ●: 셀 중심 노드
            O: 표면 온도 노드
            R: 셀 열저항
            
                     T[i-1]  T_L[i] T[i]  T_R[i]  T[i+1]
            ... O───────●──────O──────●─────O───────●─── ...
                        
                        ───q_in[i]───>●───q_out[i]──>
            
            ... O────R[i-1]────O────R[i]────O────R[i+1]─ ...
            
            셀 중심 노드간 열류가 일정하다 가정하면 아래 (1)과 (2)를 유도할 수 있다.
            q_in[i]  = T[i-1] - T_L[i] / R[i-1] = T[i-1] - T[i] / R[i] .....(1)
            q_out[i] = T_R[i] - T[i+1] / R[i+1] = T[i] - T[i+1] / R[i+1] .....(2)
            
            식 (1)과 (2)를, 각 셀의 좌우 표면온도에 대해 정리해 다음과 같이 정리할 수 있음
            '''
            nominator_T_L = self.T[n+1,:-1]/(self.R[:-1]/2) + self.T[n+1,1:]/(self.R[1:]/2)
            denominator_T_L = 1/(self.R[:-1]/2) + 1/(self.R[1:]/2)
            self.T_L[n+1,1:] = (nominator_T_L / denominator_T_L)
            
            nominator_T_R = self.T[n+1,:-1]/(self.R[:-1]/2) + self.T[n+1,1:]/(self.R[1:]/2)
            denominator_T_R = 1/(self.R[:-1]/2) + 1/(self.R[1:]/2)
            self.T_R[n+1,:-1] = (nominator_T_R / denominator_T_R)
            #########################################################################################################################################################

            # Heatflux
            self.q_in[n+1,1:]   = self.K_L[1:]*(self.T[n+1,:-1] - self.T[n+1,1:])
            self.q_in[n+1,0]    = self.K_L[0]*(self.T_L[n+1,0] - self.T[n+1,0])
            self.q_out[n+1,:-1] = self.K_R[:-1]*(self.T[n+1,:-1] - self.T[n+1,1:])
            self.q_out[n+1,-1]  = self.K_R[-1]*(self.T[n+1,-1] - self.T_R[n+1,-1])
            self.q[n+1,:]       = (self.q_in[n+1,:] + self.q_out[n+1,:])/2
            
            # Broadcasting
            T0 = T0.reshape(len(T0), 1)  # Reshape for broadcasting (tN, 1)

            # half time matrix
            self.T0_half  = half_time(T0, axis=0) # (tN, DN)
            self.T_L_half = half_time(self.T_L, axis=0) # (tN, DN)
            self.T_R_half = half_time(self.T_R, axis=0) # (tN, DN)
            self.T_half   = half_time(self.T, axis=0) # (tN, DN)

            self.q_in_half  = half_time(self.q_in, axis=0) # (tN, DN)
            self.q_out_half = half_time(self.q_out, axis=0) # (tN, DN)
            self.q_half     = half_time(self.q, axis=0) # (tN, DN)
            
            # Update exergy results
            self.CXcR= (1/self.K)*(self.T0_half*(self.q_half/self.T_half)**2) # Exergy consumption rate [W/m2]
            
    def solve_pseudo_unsteady_exergy_conduction(self, T0: np.ndarray, Left_BC: np.ndarray, Right_BC: np.ndarray): # --------------(08.02 작업)
        """
        Pseudo-unsteady state exergy conduction calculation.
        
        Parameters:
        -----------
        T0 : np.ndarray
            Outdoor (environment) temperature array, shape (tN,)
        Left_BC : np.ndarray
            Left boundary temperature array, shape (tN,)
        Right_BC : np.ndarray
            Right boundary temperature array, shape (tN,)

        Returns:
        --------
        dict
            Dictionary containing temperature, interface temperature, heat flux, exergy consumption rate, and Carnot efficiency arrays.
        """

        # unit conversion
        Left_BC  = C2K(Left_BC)
        Right_BC = C2K(Right_BC)
        T0       = C2K(T0)

        # Check if Left_BC and Right_BC have the same length
        if len(Left_BC) != len(Right_BC):
            raise ValueError("Left_BC and Right_BC must have the same length.")
        
        self.tN = len(Left_BC)  # Number of time steps

        # Preallocate arrays
        self.T = np.zeros((self.tN, self.DN))
        self.T_intf = np.zeros((self.tN, self.DN))
        
        # Boundary temperatures
        Tis = Right_BC.copy()
        Tis = np.reshape(Tis, (len(Tis), 1))
        
        # Total heat flux (spatially constant)
        self.q = (Left_BC - Right_BC) / (self.R_c_left + self.R_tot + self.R_c_right) # (tN,)
        self.q = np.reshape(self.q, (len(self.q), 1)) # (tN, 1)

        self.T_surf_left = Left_BC - self.q.flatten() * self.R_c_left # (tN,)
        self.T_surf_right = Right_BC + self.q.flatten() * self.R_c_right # (tN,)
        
        self.T_surf_left = np.reshape(self.T_surf_left, (len(self.T_surf_left), 1)) # (tN, 1)
        self.T_surf_right = np.reshape(self.T_surf_right, (len(self.T_surf_right), 1)) # (tN, 1)

        # Cumulative resistances ############################################################################
        '''
        누적 열저항값을 통해 온도 값을 알고 있는 boundary condition으로 부터 온도 값을 알고자 하는 노드까지의 사이 열저항을 통해 온도를 계산함
        '''
        self.R_L_cumsum = np.cumsum(self.R_L)
        self.R_cumsum   = np.cumsum(self.R)
        ######################################################################################################
        
        # Node and interface temperatures
        for n in range(self.tN):
            self.T[n, :]      = self.T_surf_left[n, 0] - self.q[n,0] * self.R_L_cumsum
            self.T_intf[n, :] = self.T_surf_left[n, 0] - self.q[n,0] * self.R_cumsum

        # Heat flux arrays
        q_intf = np.tile(self.q, (self.tN, self.DN + 1)) # (tN, DN+1)
        q_node = np.tile(self.q, (self.tN, self.DN)) # (tN, DN)

        # Interface temperatures
        self.T_intf_BC = np.concatenate((self.T_surf_left, self.T_intf), axis=1) # (tN, DN+1)

        # Exergy consumption rate ################################################################################
        '''
        T0를 reshape하여 (tN, 1) 형태의 열벡터로 변환해야 (tN,DN) 배열로 브로드캐스팅이 가능함.
        '''
        self.CXcR = self.K * (self.T_intf_BC[:, :-1] - self.T_intf_BC[:, 1:]) ** 2 * T0.reshape(-1, 1) / (self.T_intf_BC[:, :-1] * self.T_intf_BC[:, 1:])
        ########################################################################################################################
    
    def print_state(self):
        """
        현재 상태를 출력하는 메서드입니다.
        """
        print(f"Simulation parameters" + "="* 20)
        print(f"Simulation time steps: {self.tN} s")
        print(f"Simulation period: {self.dt} hours")
        print(f" ")

        print(f"Total discretization nodes: {self.DN}")
        print(f"Total thickness: {self.thick} m")
        print(f" ")
        print(f"Node positions (cm): {self.node_pos_arr}")
        print(f"Cell surface positions (cm): {self.cell_surf_pos_arr}")
        print(f" ")
        print(f"Thermal conductance (W/m2K): {self.K}")
        print(f"Thermal resistance (m2K/W): {self.R}")
        print(f"Volumetric heat capacity (J/m3K): {self.C}")
        print(f"Specific heat capacity (J/kgK): {self.c}")

        print(f"boundary condition: h_c_left = {self.h_c_left}(W/m2K), h_c_right = {self.h_c_right}(W/m2K)")
        print(f"boundary condition: R_c_left = {self.R_c_left}(m2K/W), R_c_right = {self.R_c_right}(m2K/W)")
#%%
# Example usage:
layer1 = Layer(L=0.10, dx=0.01, k=1, c=800, rho=2000)  # Example layer
Wall = Construction(layers=[layer1])

dt = 60 #[s] 
PST = 60 # PS:Pre Simulation[h]
TST = 72 # TS:Total Simulation[h]
MST = TST - PST # MS:Main Simulation[h]

tN   = int(TST*c.h2s/dt+2) # Number of time steps +2 (120.0 - 144.0 + dt [h])
ts_s = np.array([dt*i for i in range(tN)]) # time step list [t1,t2,..., tN]
ts_m = ts_s*c.s2m; #minute
ts_h = ts_s*c.s2h; #hour

ts_PST = int(PST*c.h2s/dt) # Number of pre-simulation time steps
ts_TST = int(TST*c.h2s/dt)+1 # Number of total simulation time steps

LBC = np.array([20 + 10 * math.sin(2*math.pi*n/c.d2h) for n in ts_h])
# LBC = np.array([30 for _ in ts_h])
T0 = LBC.copy()
RBC = np.array([20 for _ in ts_h])

Wall.boundary_layer(15, None) # 좌우측 대류 열전달 계수 디폴트 값은 None으로
Wall.solve_unsteady_exergy_conduction(T0 = T0, Left_BC=LBC, Right_BC=RBC, T_init=20, dt=dt)

# %%
# Visualize Wall.T (temperature) and Wall.q (heat flux) using imshow and quiver
import matplotlib.pyplot as plt

# plt.plot(ts_h, LBC[:], label='Left Boundary Condition')
# plt.plot(ts_h, RBC[:], label='Right Boundary Condition')

# num_idx = 4
num_idx_list = [2, 4, 6] # Example node indices to plot
for num_idx in num_idx_list:
    plt.plot(ts_h, K2C(Wall.T[:,num_idx]), label=f'Temperature at Node {num_idx}')


# print(f"Node max temperature: {K2C(Wall.T[:,num_idx]).max():.2f} °C, min temperature: {K2C(Wall.T[:,num_idx]).min():.2f} °C")
# plt.plot(ts_h, RBC[:], label='Right Boundary Condition')

plt.legend()
#%% 
# plt.plot(ts_h, LBC[:], label='Left Boundary Condition')
for num_idx in num_idx_list:
    plt.plot(ts_h, Wall.q[:,num_idx], label=f'Heat Flux at Node {num_idx}')
plt.legend()

# %%
print(Wall.R_tot + Wall.R_c_left + Wall.R_c_right)
print(Wall.R_tot)
# 30/(Wall.R_tot + Wall.R_c_left + Wall.R_c_right)

# %%
