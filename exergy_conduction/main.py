#%%
import numpy as np
import pandas as pd
from typing import List
from dataclasses import dataclass
import warnings
# import calc_util as cu
from . import calc_util as cu
from . import time_steps
import math


#%%
### 1. Helper Functions

def C2K(temp_C: float) -> float:
    return temp_C + 273.15

def K2C(temp_K: float) -> float:
    return temp_K - 273.15

## 1.3 Array and DataFrame Conversion Functions
def _to_float_array(values) -> np.ndarray:
    """
    숫자, 리스트, 배열, pandas Series를 저장된 순서 그대로 float64 배열로 바꿉니다.
    마스크 배열에서 가려진 값은 NaN이 됩니다.
    """
    return np.ma.asarray(values, dtype=float).filled(np.nan)

def arr2df(arr: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(arr)

def df2arr(df: pd.DataFrame) -> np.ndarray:
    return df.values

def midpoint_interpolate(mat, axis):

    """
    배열의 연속된 요소들 사이의 행방향의 중점값을 반환합니다.

    Parameters:
    -----------
    mat : np.ndarray
        입력 배열 (1D 또는 2D)
    axis : int
        보간할 축 (0: 행 방향, 1: 열 방향)
        
    Returns:
    --------
    np.ndarray
        중점값이 계산된 배열 (원본보다 해당 축에서 1 작은 크기)
        
    Examples:
    -----------
    >>> import numpy as np
    >>> arr = np.array([1, 3, 5, 7])
    
    >>> midpoint_interpolate(arr, axis=0)
    array([2., 4., 6.])
    
    >>> mat = np.array([[1, 2, 3],
    ...                 [4, 5, 6]])
    
    >>> midpoint_interpolate(mat, axis=0)
    array([[2.5, 3.5, 4.5]])
    
    >>> midpoint_interpolate(mat, axis=1)
    array([[1.5, 2.5],
           [4.5, 5.5]])
           
    """
    if mat.ndim == 1:
        return (mat[:-1] + mat[1:]) / 2
    elif mat.ndim == 2:
        if axis == 0:
            return (mat[:-1,:] + mat[1:,:]) / 2
        elif axis == 1:
            return (mat[:,:-1] + mat[:,1:]) / 2
    else:
        raise ValueError("지원되지 않는 배열 차원입니다.")

def eliminate_last_row(mat: np.ndarray) -> np.ndarray:
    """
    2D 배열의 마지막 행을 제거합니다.
    비정상상태 엑서지 전도의 경우 마지막 타임스텝에서의 엑서지 물리량을 얻기 위해 데이터를 얻고자 하는 타임스텝보다 하나 더 많은
    타임스텝에서의 온도와 열류 데이터까지 계산하게됨. 따라서 마지막 행을 제거하여 원하는 타임스텝에 맞게 조정하는 역할을 하는 함수임.
    
    pseudo-unsteady 엑서지 전도의 경우, 에너지, 엑서지 계산이 동일 타임스텝에서 동시에 이뤄지므로 애초에 타임스텝의 수를 조절하는
    경계조건 배열의 크기를 데이터를 얻고자 하는 타임스텝 수에 맞추어 입력하면 됨

    Parameters:
    -----------
    mat : np.ndarray
        입력 배열 (1D or 2D)
        
    Returns:
    --------
    np.ndarray
        마지막 행이 제거된 배열
    """
    if mat.ndim == 1:
        return mat[:-1]
    if mat.ndim == 2:
        return mat[:-1, :]
    else:
        raise ValueError("지원되지 않는 배열 차원입니다.")
    
#%%
@dataclass
class Layer:
    L: float  # Length [m]
    dx: float # dx [m]
    k: float  # Thermal conductivity [W/mK]
    c: float  # Specific heat capacity [J/kgK]
    rho: float # Density [kg/m3]

    def __post_init__(self):
        # float32 등의 물성도 배정밀도로 계산한다. 낮은 정밀도로는 셀 사이의 작은 온도차와 열류를 구할 수 없다.
        self.L, self.dx, self.k, self.c, self.rho = map(float, (self.L, self.dx, self.k, self.c, self.rho))
        N = self.L / self.dx
        if not np.isclose(N, round(N)):
            raise ValueError(f"L ({self.L}) must be divisible by dx ({self.dx}).")
        self.DN = int(round(N))
        
        # Thermal properties of the layer
        self.C = self.c * self.rho  # Volumetric heat capacity [J/m3K]
        self.R = self.dx / self.k  # Thermal resistance [m2K/W]
        self.K = self.k / self.dx  # Thermal conductance [W/m2K]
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
        self.node_pos = np.array([np.cumsum(self.dx)[i] - self.dx[i]/2 for i in range(self.DN)])*cu.m2cm
        self.node_pos_with_BC = np.array([0] + [np.cumsum(self.dx)[i] - self.dx[i]/2 for i in range(self.DN)] + [self.thick])*cu.m2cm
        self.cell_surf_pos = np.array([0] + [np.cumsum(self.dx)[i] for i in range(self.DN)])*cu.m2cm

        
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
        self.h_c_left = float(h_c_left) if h_c_left is not None else np.inf
        self.h_c_right = float(h_c_right) if h_c_right is not None else np.inf
        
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
            - 시간 간격 dt 동안의 왼쪽 경계 평균 온도 (좌측 boundary layer를 None로 지정한 경우, Construction의 좌측 표면 온도, None이 아닌 경우, 좌측 boundary layer(공기층)의 온도)
        Right_BC : float
            - unit [K]
            - 시간 간격 dt 동안의 오른쪽 경계 평균 온도 (우측 boundary layer를 None로 지정한 경우, Construction의 우측 표면 온도, None이 아닌 경우, 우측 boundary layer(공기층)의 온도)
        dt : float
            시간 간격

        Returns:
        --------
        np.ndarray
            다음 시간 단계의 온도 배열
        """
        
        T = _to_float_array(T).reshape(self.DN)
        boundary = _to_float_array([Left_BC, Right_BC]).reshape(2)
        return time_steps.crank_nicolson(*self._linear_system(), dt).apply(T, boundary, boundary)

    def _neighbour_conductances(self) -> tuple[np.ndarray, np.ndarray]:
        """
        각 셀 중심에서 왼쪽, 오른쪽 이웃 노드까지의 열전달률 [W/m2K]을 반환합니다.
        양 끝 셀의 이웃은 경계 온도이며, boundary_layer로 지정한 대류 열저항을 포함합니다.
        """
        R_L_eff = self.R_L.copy(); R_L_eff[0] += self.R_c_left
        R_R_eff = self.R_R.copy(); R_R_eff[-1] += self.R_c_right
        return 1/R_L_eff, 1/R_R_eff

    def _linear_system(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        셀 온도의 방정식 capacity * dT/dt = -G @ T + g @ [Left_BC, Right_BC]의 계수 G, g, capacity를 반환합니다.

        물성과 대류 열전달 계수가 바뀔 수 있으므로 결과를 저장하지 않고 해석할 때마다 새로 계산합니다.
        """
        K_left, K_right = self._neighbour_conductances()
        N = self.DN
        G = np.zeros((N, N))
        np.fill_diagonal(G, K_left + K_right)
        np.fill_diagonal(G[1:], -K_left[1:])
        np.fill_diagonal(G[:, 1:], -K_right[:-1])
        g = np.zeros((N, 2))
        g[0,0], g[-1,1] = K_left[0], K_right[-1]
        return G, g, self.dx * self.C

    def solve_unsteady_exergy_conduction(self, T0: np.ndarray, Left_BC: np.ndarray, Right_BC: np.ndarray, T_init: float, dt: float, method: str = "crank-nicolson"):
        """
        1차원 열전도 문제를 해결하는 메서드입니다.

        배열의 n번째 값은 시각 n*dt의 온도이며, 경계 온도가 스텝 안에서 선형으로 변한다고 가정합니다.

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
        method : str
            - "crank-nicolson" (기본값): dt가 격자에 비해 크고 온도가 갑자기 바뀌면 해가 진동할 수 있음
            - "exact": 격자로 나눈 방정식을 시간에 대해 오차 없이 적분함. dt가 커도 진동하지 않으며, 결과의
              half 배열은 스텝 양 끝의 평균 대신 스텝 동안의 실제 평균임. 셀 크기에 따른 오차는 그대로 남음

        Returns:
        --------
        None
            결과는 self.results['unsteady'] 딕셔너리에 저장됩니다.

        Warns:
        ------
        RuntimeWarning
            계산된 온도가 그 시각까지의 초기 온도와 경계 온도 범위를 벗어난 경우. 실제 열전도에서는 생길 수
            없으며, dt가 격자에 비해 커서 "crank-nicolson"의 해가 진동할 때 발생합니다.
        """
        self._check_method(method)

        # Initialize results dictionary if not exists
        if not hasattr(self, 'results'):
            self.results = {}
        
        # Create unsteady results container
        self.results['unsteady'] = {}

        # unit conversion
        Left_BC  = C2K(_to_float_array(Left_BC))
        Right_BC = C2K(_to_float_array(Right_BC))
        T0       = C2K(_to_float_array(T0))
        T_init   = C2K(_to_float_array(T_init))
        
        # Check if Left_BC and Right_BC have the same length
        if len(Left_BC) != len(Right_BC):
            raise ValueError("Left_BC and Right_BC must have the same length.")
        
        tN = len(Left_BC) # Number of time steps
        self.tN = tN  # Store for later use

        boundary = np.column_stack((Left_BC, Right_BC))
        T, T_half = self._solve_temperatures(boundary, dt, method, T_init)
        lowest  = np.minimum(np.minimum.accumulate(boundary.min(axis=1)), T[0].min())
        highest = np.maximum(np.maximum.accumulate(boundary.max(axis=1)), T[0].max())
        self._warn_outside_physical_range(T, lowest, highest, "initial and boundary temperatures so far", dt)
        self._store_transient_results('unsteady', T, T_half, boundary, T0, dt, method)

    def solve_periodic_exergy_conduction(self, T0: np.ndarray, Left_BC: np.ndarray, Right_BC: np.ndarray, dt: float, method: str = "crank-nicolson"):
        """
        한 주기의 경계 온도가 끝없이 반복될 때의 온도, 열류, 엑서지 소비율을 계산합니다.

        같은 주기를 충분히 오래 반복한 solve_unsteady_exergy_conduction의 마지막 주기와 같은 결과를 초기 온도와
        예비 계산 없이 구합니다. 배열의 n번째 값은 시각 n*dt의 온도이며, 주기의 시작과 끝을 모두 포함합니다.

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
        dt : float
            - unit [s]
            - 시간 간격
        method : str
            - "crank-nicolson" (기본값) 또는 "exact". solve_unsteady_exergy_conduction과 같음

        Returns:
        --------
        None
            결과는 self.results['periodic'] 딕셔너리에 저장됩니다. 항목은 self.results['unsteady']와 같으며,
            첫 행의 열류도 다른 행과 같이 계산한 값입니다.

        Raises:
        -------
        ValueError
            dt가 양수가 아니거나, 배열에 NaN이나 무한대가 있거나, 세 배열의 길이가 다르거나, 첫 값과 마지막 값의
            차이가 1e-6 K보다 큰 경우. 이보다 작은 차이는 반올림 오차로 보고 마지막 값을 첫 값으로 바꿉니다.

        Warns:
        ------
        RuntimeWarning
            계산된 온도가 한 주기의 경계 온도 범위를 벗어난 경우
        """
        self._check_method(method)
        if np.ndim(dt) or not 0 < dt < np.inf:
            raise ValueError(f"dt must be a positive number of seconds, not {dt!r}.")
        T0, Left_BC, Right_BC = (_to_float_array(arr) for arr in (T0, Left_BC, Right_BC))
        if not T0.shape == Left_BC.shape == Right_BC.shape == (T0.size,) or T0.size < 2:
            raise ValueError("T0, Left_BC and Right_BC must be one-dimensional with the same length of at least two.")
        for name, arr in (("T0", T0), ("Left_BC", Left_BC), ("Right_BC", Right_BC)):
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} must not contain missing or infinite values.")
            if abs(arr[-1] - arr[0]) > 1e-6:
                raise ValueError(
                    f"{name} must hold one period including both ends, so its first and last values must be equal. "
                    f"If the end is missing, append the first value: np.append({name}, {name}[0])."
                )
        T0, Left_BC, Right_BC = (C2K(np.append(arr[:-1], arr[0])) for arr in (T0, Left_BC, Right_BC))

        if not hasattr(self, 'results'):
            self.results = {}
        self.tN = len(Left_BC)

        boundary = np.column_stack((Left_BC, Right_BC))
        T, T_half = self._solve_temperatures(boundary, dt, method)
        lowest, highest = (np.full(len(T), limit) for limit in (boundary.min(), boundary.max()))
        self._warn_outside_physical_range(T, lowest, highest, "boundary temperatures", dt)
        self._store_transient_results('periodic', T, T_half, boundary, T0, dt, method)

    @staticmethod
    def _check_method(method: str) -> None:
        """시간 적분 방법의 이름이 아니면 ValueError를 냅니다."""
        if method not in ("crank-nicolson", "exact"):
            raise ValueError(f'method must be "crank-nicolson" or "exact", not {method!r}.')

    def _solve_temperatures(self, boundary: np.ndarray, dt: float, method: str, T_init: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        모든 시각의 셀 온도, shape (tN, DN)와 스텝마다의 평균 온도, shape (tN-1, DN)를 계산합니다.
        T_init이 None이면 초기 온도에서 시작하는 대신 boundary가 반복될 때의 온도를 구합니다.
        """
        K_left, K_right = self._neighbour_conductances()
        wall = np.append(K_left, K_right[-1]), self.dx * self.C, dt
        # The wall and dt stay the same during one simulation, so the matrices of a time step are computed once.
        if method == "exact":
            step, mean = time_steps.exact(*wall)
        elif T_init is not None:
            step = time_steps.crank_nicolson(*self._linear_system(), dt)
        T = time_steps.repeating_state(*wall, boundary, method) if T_init is None else time_steps.march(step, boundary, T_init)
        if method == "exact":
            return T, mean.apply(T[:-1], boundary[:-1], boundary[1:])
        return T, midpoint_interpolate(T, axis=0)

    def _store_transient_results(self, simulation_type: str, T: np.ndarray, T_half: np.ndarray, boundary: np.ndarray, T0: np.ndarray, dt: float, method: str) -> None:
        """
        셀 온도에서 표면 온도, 열류, 엑서지 소비율을 계산해 self.results[simulation_type]과 속성에 저장합니다.

        Parameters:
        -----------
        simulation_type : str
            'unsteady' 또는 'periodic'
        T, T_half : np.ndarray
            _solve_temperatures가 계산한 셀 온도와 스텝 평균 온도 [K]
        boundary : np.ndarray
            왼쪽, 오른쪽 경계 온도 [K], shape (tN, 2)
        T0 : np.ndarray
            환경 온도 [K], shape (tN,)
        dt, method
            결과에 함께 저장할 시간 간격 [s]과 시간 적분 방법
        """
        T_L, T_R, q_in, q_out = self._surface_temperatures_and_fluxes(T, boundary)
        boundary_half = midpoint_interpolate(boundary, axis=0)

        # The half arrays hold the mean over each time step, shape (tN-1, DN)
        if simulation_type == 'unsteady' and method == "crank-nicolson":
            # The first row holds the initial temperature at the surfaces and zero heat flux.
            T_L[0], T_R[0], q_in[0], q_out[0] = T[0], T[0], 0, 0
            T_L_half, T_R_half, q_in_half, q_out_half = (midpoint_interpolate(arr, axis=0) for arr in (T_L, T_R, q_in, q_out))
        else:
            T_L_half, T_R_half, q_in_half, q_out_half = self._surface_temperatures_and_fluxes(T_half, boundary_half)
        q      = (q_in + q_out)/2
        q_half = (q_in_half + q_out_half)/2

        # Broadcasting for exergy calculations
        T0 = T0.reshape(len(T0), 1)  # Reshape for broadcasting (tN, 1)
        T0_half = midpoint_interpolate(T0, axis=0) # (tN-1, 1)

        # Update exergy results
        CXcR = (1/self.K)*(T0_half*(q_half/T_half)**2) # Exergy consumption rate [W/m2]

        # 첫 스텝의 시작 열류를 0으로 두는 q_in_half와 달리, 수지에는 모든 스텝에서 실제 평균 열류를 씀
        K_left, K_right = self._neighbour_conductances()
        q_left  = K_left[0]*(boundary_half[:,0] - T_half[:,0])
        q_right = K_right[-1]*(T_half[:,-1] - boundary_half[:,1])
        # log(T_끝/T_시작)는 온도 변화가 작으면 유효숫자를 잃으므로 log1p를 씀. dt가 longdouble이어도 결과는 float64
        dT = np.diff(T, axis=0)
        X_stored = self.dx*self.C*(dT - T0_half*np.log1p(dT/T[:-1]))/float(dt)

        # Store all results in dictionary
        self.results[simulation_type] = {
            'T': eliminate_last_row(T),           # Node temperatures [K]
            'T_L': eliminate_last_row(T_L),       # Left surface temperatures [K]
            'T_R': eliminate_last_row(T_R),       # Right surface temperatures [K]
            'q_in': eliminate_last_row(q_in),    # Heat flux in [W/m2]
            'q_out': eliminate_last_row(q_out),   # Heat flux out [W/m2]
            'q': eliminate_last_row(q),           # Average heat flux [W/m2]
            'T_half': T_half,     # Half-time temperatures [K]
            'T_L_half': T_L_half, # Half-time left surface temperatures [K]
            'T_R_half': T_R_half, # Half-time right surface temperatures [K]
            'T0_half': T0_half,   # Half-time environment temperatures [K]
            'q_half': q_half,     # Half-time heat flux [W/m2]
            'q_in_half': q_in_half,  # Half-time heat flux in [W/m2]
            'q_out_half': q_out_half, # Half-time heat flux out [W/m2]
            'CXcR': CXcR,     # Exergy consumption rate [W/m2]
            **self._exergy_balance(T0_half[:,0], boundary_half, q_left, q_right, X_stored, CXcR),
            'dt': dt,         # Time step [s]
            'method': method, # Time integration method
            'simulation_type': simulation_type
        }
        
        # For backward compatibility, also set as direct attributes
        self.T     = eliminate_last_row(T) 
        self.T_L   = eliminate_last_row(T_L)
        self.T_R   = eliminate_last_row(T_R)
        self.q     = eliminate_last_row(q)
        self.q_in  = eliminate_last_row(q_in)
        self.q_out = eliminate_last_row(q_out)
        self.CXcR  = CXcR
            
    def _exergy_balance(self, T0: np.ndarray, boundary: np.ndarray, q_left: np.ndarray, q_right: np.ndarray, X_stored: np.ndarray, CXcR: np.ndarray) -> dict[str, np.ndarray]:
        """
        공기층을 포함한 벽체의 엑서지 수지를 계산해 결과 딕셔너리에 넣을 항목으로 반환합니다. 모두 [W/m2]입니다.

        X_in = X_out + X_stored의 합 + CXcR의 합 + CXcR_film_left + CXcR_film_right + X_residual

        X_in과 X_out은 q_in, q_out처럼 왼쪽에서 오른쪽으로 갈 때 양수입니다. 각 항을 따로 계산하므로 X_residual은
        셀과 스텝의 평균값을 쓰는 데서 생긴 어긋남을 보여줍니다. 격자와 스텝이 온도 변화를 충분히 나누면 dx와 dt의
        제곱에 비례해 작아집니다. 어느 항이 틀렸는지는 알려주지 않으며, 여러 항의 오차가 상쇄되면 0일 수도 있습니다.

        Parameters:
        -----------
        T0 : np.ndarray
            환경 온도 [K], shape (행 수,)
        boundary : np.ndarray
            왼쪽, 오른쪽 경계 온도 [K], shape (행 수, 2)
        q_left, q_right : np.ndarray
            왼쪽 경계에서 벽으로, 벽에서 오른쪽 경계로 흐르는 열류 [W/m2], shape (행 수,)
        X_stored, CXcR : np.ndarray
            셀마다의 엑서지 저장률과 소비율 [W/m2], shape (행 수, DN)
        """
        T_left, T_right = boundary.T
        # 열용량이 없는 공기층의 소비율 T0*q*(1/T_저온 - 1/T_고온)을, 온도 차 q*R_c로 바꿔 쓴 식
        film_left  = T0*q_left**2*self.R_c_left/(T_left*(T_left - q_left*self.R_c_left))
        film_right = T0*q_right**2*self.R_c_right/(T_right*(T_right + q_right*self.R_c_right))
        X_in, X_out = q_left*(1 - T0/T_left), q_right*(1 - T0/T_right)
        return {
            'X_in': X_in,          # Exergy flow through the left boundary [W/m2]
            'X_out': X_out,        # Exergy flow through the right boundary [W/m2]
            'X_stored': X_stored,  # Exergy storage rate of each cell [W/m2]
            'CXcR_film_left': film_left,   # Exergy consumption rate of the left air film [W/m2]
            'CXcR_film_right': film_right, # Exergy consumption rate of the right air film [W/m2]
            'X_residual': X_in - X_out - X_stored.sum(axis=1) - CXcR.sum(axis=1) - film_left - film_right, # Imbalance [W/m2]
        }

    def _surface_temperatures_and_fluxes(self, T: np.ndarray, boundary: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        셀 중심 온도와 경계 온도에서 각 셀의 양쪽 표면 온도와 열류를 계산합니다.

        식이 선형이므로 같은 시각의 값을 넣으면 그 시각의 결과가, 스텝 평균을 넣으면 스텝 평균 결과가 나옵니다.

        Parameters:
        -----------
        T : np.ndarray
            셀 중심 온도 [K], shape (행 수, DN)
        boundary : np.ndarray
            왼쪽, 오른쪽 경계 온도 [K], shape (행 수, 2)

        Returns:
        --------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            T_L, T_R [K]와 q_in, q_out [W/m2], 모두 shape (행 수, DN)
        """
        T_L, T_R, q_in, q_out = (np.empty(T.shape) for _ in range(4))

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
        T_L[:,0]  = (1 - self.R_c_left/(self.R_c_left + self.R_L[0])) * (boundary[:,0] - T[:,0]) + T[:,0] # Left surface temperature of construction
        T_R[:,-1] = (1 - self.R_c_right/(self.R_c_right + self.R_R[-1])) * (boundary[:,1] - T[:,-1]) + T[:,-1] # Right surface temperature of construction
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
        nominator   = T[:,:-1]/(self.R[:-1]/2) + T[:,1:]/(self.R[1:]/2)
        denominator = 1/(self.R[:-1]/2) + 1/(self.R[1:]/2)
        T_L[:,1:]  = nominator / denominator
        T_R[:,:-1] = nominator / denominator
        #########################################################################################################################################################

        # Heatflux
        q_in[:,1:]   = self.K_L[1:]*(T[:,:-1] - T[:,1:])
        q_in[:,0]    = self.K_L[0]*(T_L[:,0] - T[:,0])
        q_out[:,:-1] = self.K_R[:-1]*(T[:,:-1] - T[:,1:])
        q_out[:,-1]  = self.K_R[-1]*(T[:,-1] - T_R[:,-1])
        return T_L, T_R, q_in, q_out

    def _warn_outside_physical_range(self, T: np.ndarray, lowest: np.ndarray, highest: np.ndarray, limits: str, dt: float) -> None:
        """
        dt가 커서 온도가 실제 열전도에서 가능한 범위를 1 mK 넘게 벗어나면 RuntimeWarning을 냅니다.
        메시지에는 가장 크게 벗어난 시각의 온도와 범위를 적습니다.

        메시지의 dt 한계는 모든 셀에서 2*dx*C >= dt*(1/R_L + 1/R_R)를 만족하는 최대 시간 간격입니다(대류 열저항
        포함). 이 이하에서는 진동으로 범위를 벗어날 수 없으므로, 벗어난 값은 반올림 오차로 보고 경고하지 않습니다.
        충분조건이므로 더 큰 dt가 항상 문제가 되지는 않습니다. "exact"의 해는 dt와 관계없이 범위 안에 있습니다.
        입력에 NaN이 있으면 판정하지 않습니다.

        Parameters:
        -----------
        T : np.ndarray
            노드 온도 [K], shape (tN, DN)
        lowest, highest : np.ndarray
            시각마다 가능한 최저, 최고 온도 [K], shape (tN,)
        limits : str
            그 범위를 정한 온도의 이름. 메시지에 씀
        dt : float
            시간 간격 [s]
        """
        excess = np.maximum(lowest - T.min(axis=1), T.max(axis=1) - highest)
        n = np.argmax(excess)
        K_left, K_right = self._neighbour_conductances()
        dt_limit = np.min(2 * self.dx * self.C / (K_left + K_right))
        if dt <= dt_limit or not excess[n] > 1e-3:
            return
        # The 0.999 keeps the rounded value in the message below the exact limit.
        warnings.warn(
            f"With dt={dt:g} s, node temperatures after {n} steps span {K2C(T[n].min()):.3f} to {K2C(T[n].max()):.3f} °C, "
            f"outside the {K2C(lowest[n]):.3f} to {K2C(highest[n]):.3f} °C range of the {limits}. "
            f"Use a smaller time step; dt <= {0.999 * dt_limit:.4g} s rules this out for this wall.",
            RuntimeWarning,
            stacklevel=3,
        )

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
        None
            결과는 self.results['pseudo_unsteady'] 딕셔너리에 저장됩니다.
        """

        # Initialize results dictionary if not exists
        if not hasattr(self, 'results'):
            self.results = {}
        
        # Create pseudo_unsteady results container
        self.results['pseudo_unsteady'] = {}

        # unit conversion
        Left_BC  = C2K(Left_BC)
        Right_BC = C2K(Right_BC)
        T0       = C2K(T0)

        # Check if Left_BC and Right_BC have the same length
        if len(Left_BC) != len(Right_BC):
            raise ValueError("Left_BC and Right_BC must have the same length.")
        
        tN = len(Left_BC)  # Number of time steps
        self.tN = tN  # Store for later use

        # Preallocate arrays
        T = np.zeros((tN, self.DN))
        T_intf = np.zeros((tN, self.DN))
        
        # Boundary temperatures
        Tis = Right_BC.copy()
        Tis = np.reshape(Tis, (len(Tis), 1))
        
        # Total heat flux (spatially constant)
        q = (Left_BC - Right_BC) / (self.R_c_left + self.R_tot + self.R_c_right) # (tN,)
        q = np.reshape(q, (len(q), 1)) # (tN, 1)

        T_surf_left = Left_BC - q.flatten() * self.R_c_left # (tN,)
        T_surf_right = Right_BC + q.flatten() * self.R_c_right # (tN,)
        
        T_surf_left = np.reshape(T_surf_left, (len(T_surf_left), 1)) # (tN, 1)
        T_surf_right = np.reshape(T_surf_right, (len(T_surf_right), 1)) # (tN, 1)

        # Cumulative resistances ############################################################################
        '''
        누적 열저항값을 통해 온도 값을 알고 있는 boundary condition으로 부터 온도 값을 알고자 하는 노드까지의 사이 열저항을 통해 온도를 계산함
        '''
        R_L_cumsum = np.cumsum(self.R_L)
        R_cumsum   = np.cumsum(self.R)
        ######################################################################################################
        
        # Node and interface temperatures
        for n in range(tN):
            T[n, :]      = T_surf_left[n, 0] - q[n,0] * R_L_cumsum
            T_intf[n, :] = T_surf_left[n, 0] - q[n,0] * R_cumsum

        # Heat flux arrays
        q_intf = np.tile(q, (1, self.DN + 1)) # (tN, DN+1)
        q_node = np.tile(q, (1, self.DN)) # (tN, DN)

        # Interface temperatures
        T_intf_BC = np.concatenate((T_surf_left, T_intf), axis=1) # (tN, DN+1)

        # Exergy consumption rate ################################################################################
        '''
        T0를 reshape하여 (tN, 1) 형태의 열벡터로 변환해야 (tN,DN) 배열로 브로드캐스팅이 가능함.
        '''
        CXcR = self.K * (T_intf_BC[:, :-1] - T_intf_BC[:, 1:]) ** 2 * T0.reshape(-1, 1) / (T_intf_BC[:, :-1] * T_intf_BC[:, 1:])
        ########################################################################################################################
        
        # Store all results in dictionary
        self.results['pseudo_unsteady'] = {
            'T': T,                   # Node temperatures [K]
            'T_intf': T_intf,         # Interface temperatures [K]
            'T_surf_left': T_surf_left,   # Left surface temperatures [K]
            'T_surf_right': T_surf_right, # Right surface temperatures [K]
            'T_intf_BC': T_intf_BC,   # Interface temperatures with BC [K]
            'q': q,                   # Heat flux [W/m2]
            'q_intf': q_intf,         # Interface heat flux [W/m2] 
            'q_node': q_node,         # Node heat flux [W/m2]
            'CXcR': CXcR,             # Exergy consumption rate [W/m2]
            # float32 입력에서도 온도 비를 배정밀도로 계산해야 수지가 맞으므로 T0를 float64로 바꿈
            **self._exergy_balance(T0.reshape(-1).astype(float), np.column_stack((Left_BC, Right_BC)), q[:,0], q[:,0], np.zeros_like(CXcR), CXcR),
            'R_L_cumsum': R_L_cumsum, # Cumulative left resistances
            'R_cumsum': R_cumsum,     # Cumulative resistances
            'simulation_type': 'pseudo_unsteady'
        }
        
        # For backward compatibility, also set as direct attributes
        self.T = T
        self.T_intf = T_intf
        self.T_surf_left = T_surf_left
        self.T_surf_right = T_surf_right
        self.T_intf_BC = T_intf_BC
        self.q = q
        self.CXcR = CXcR
    
    def print_simulation_summary(self, simulation_type='unsteady'):
        """
        시뮬레이션 완료 후 전반적인 결과 요약을 출력하는 메서드입니다.

        벽체 전체의 평균 엑서지 소비율 [W/m²]을 출력하고, 시간 간격이 있는 'unsteady'와 'periodic' 결과에는 이를
        시간으로 적분한 총 엑서지 소비량 [kJ/m²]을 함께 출력합니다.
        
        Parameters:
        -----------
        simulation_type : str
            출력할 시뮬레이션 유형 ('unsteady', 'periodic' 또는 'pseudo_unsteady')
        """
        # Check if results exist
        if not hasattr(self, 'results') or simulation_type not in self.results:
            print(f"❌ {simulation_type} 시뮬레이션이 아직 실행되지 않았습니다.")
            return
        
        results = self.results[simulation_type]
        T = results['T']
        dt = results.get('dt')  # pseudo_unsteady 결과에는 시간 간격이 없음
        steps = len(T)
        
        print("=" * 60)
        print(f"🔥 EXERGY CONDUCTION SIMULATION SUMMARY ({simulation_type.upper()})")
        print("=" * 60)
        
        # 기본 정보
        print(f"📊 Construction Information:")
        print(f"   • Layer count: {self.layer_num}")
        print(f"   • Total thickness: {self.thick:.3f} m ({self.thick*100:.1f} cm)")
        print(f"   • Discretization nodes: {self.DN}")
        print(f"   • Total thermal resistance: {self.R_tot:.4f} m²K/W")
        print()
        
        # 시뮬레이션 정보
        print(f"⏱️  Simulation Information:")
        print(f"   • Time steps: {steps}")
        if dt is not None:
            print(f"   • Time interval: {dt} seconds ({dt/60:.1f} minutes)")
            duration = "Repeating period" if simulation_type == 'periodic' else "Total simulation time"
            print(f"   • {duration}: {steps * dt / 3600:.1f} hours")
            print(f"   • Time integration: {results['method']}")
        print()
        
        # 경계조건 정보
        print(f"🌡️  Boundary Conditions:")
        if np.isinf(self.h_c_left):
            print(f"   • Left boundary: Fixed temperature (h_c = ∞)")
        else:
            print(f"   • Left boundary: Convection (h_c = {self.h_c_left:.1f} W/m²K)")
        
        if np.isinf(self.h_c_right):
            print(f"   • Right boundary: Fixed temperature (h_c = ∞)")
        else:
            print(f"   • Right boundary: Convection (h_c = {self.h_c_right:.1f} W/m²K)")
        print()
        
        # 온도 분석
        T_celsius = K2C(T)
        print(f"🌡️  Temperature Analysis:")
        print(f"   • Overall temperature range: {T_celsius.min():.2f}°C ~ {T_celsius.max():.2f}°C")
        print(f"   • Temperature variation: {T_celsius.max() - T_celsius.min():.2f}°C")
        
        # 각 노드별 온도 범위
        for i in range(self.DN):
            node_temp = T_celsius[:, i]
            print(f"   • Node {i+1:2d} ({self.node_pos[i]:5.1f}cm): {node_temp.min():6.2f}°C ~ {node_temp.max():6.2f}°C")
        print()
        
        # 열류 분석
        if 'q' in results:
            q = results.get('q_half', results['q'])  # 시간 간격이 있으면 스텝마다의 평균 열류
            print(f"🔥 Heat Flux Analysis:")
            print(f"   • Heat flux range: {q.min():.2f} ~ {q.max():.2f} W/m²")
            print(f"   • Average heat flux: {q.mean():.2f} W/m²")
            print(f"   • Maximum heat flux magnitude: {np.abs(q).max():.2f} W/m²")
            print()
        
        # 엑서지 소비율 분석
        if 'CXcR' in results:
            CXcR = results['CXcR']
            print(f"⚡ Exergy Consumption Rate Analysis:")
            print(f"   • Exergy consumption range per node: {CXcR.min():.6f} ~ {CXcR.max():.6f} W/m²")
            if dt is not None:
                print(f"   • Total wall exergy consumption: {CXcR.sum() * dt * cu.J2kJ:.6f} kJ/m²")
            print(f"   • Average wall exergy consumption rate: {CXcR.sum(axis=1).mean():.6f} W/m²")
            
            # 노드별 평균 엑서지 소비율
            node_avg_CXcR = CXcR.mean(axis=0)
            max_CXcR_node = np.argmax(node_avg_CXcR)
            print(f"   • Highest exergy consumption node: Node {max_CXcR_node+1} ({node_avg_CXcR[max_CXcR_node]:.6f} W/m²)")
            print()
        
        # 엑서지 수지
        film = results['CXcR_film_left'] + results['CXcR_film_right']
        print(f"⚖️  Exergy Balance (average rates):")
        print(f"   • Entering through the left boundary: {results['X_in'].mean():.6f} W/m²")
        print(f"   • Leaving through the right boundary: {results['X_out'].mean():.6f} W/m²")
        print(f"   • Stored in the wall: {results['X_stored'].sum(axis=1).mean():.6f} W/m²")
        print(f"   • Consumed in the wall: {results['CXcR'].sum(axis=1).mean():.6f} W/m²")
        print(f"   • Consumed in the air films: {film.mean():.6f} W/m²")
        print(f"   • Residual of the grid and time step: {results['X_residual'].mean():.6f} W/m²")
        print()

        # 레이어별 정보
        print(f"🧱 Layer Details:")
        start_idx = 0
        for i, layer in enumerate(self.layers):
            end_idx = start_idx + layer.DN
            layer_temp = T_celsius[:, start_idx:end_idx]
            print(f"   • Layer {i+1}: {layer.L*100:.1f}cm thick, {layer.DN} nodes")
            print(f"     - Material: k={layer.k:.2f} W/mK, ρ={layer.rho:.0f} kg/m³, c={layer.c:.0f} J/kgK")
            print(f"     - Temperature range: {layer_temp.min():.2f}°C ~ {layer_temp.max():.2f}°C")
            start_idx = end_idx
        
        print("=" * 60)
    
    # 딱히 쓸모 없어보임 ===================================================================
    def get_results(self, simulation_type='unsteady'):
        """
        특정 시뮬레이션 타입의 결과를 반환하는 메서드입니다.
        
        Parameters:
        -----------
        simulation_type : str
            반환할 시뮬레이션 유형 ('unsteady', 'periodic' 또는 'pseudo_unsteady')
            
        Returns:
        --------
        dict or None
            해당 시뮬레이션의 결과 딕셔너리, 없으면 None
        """
        if hasattr(self, 'results') and simulation_type in self.results:
            return self.results[simulation_type]
        else:
            print(f"❌ {simulation_type} 시뮬레이션 결과가 없습니다.")
            return None
    
    def list_available_results(self):
        """
        사용 가능한 시뮬레이션 결과 목록을 출력하는 메서드입니다.
        """
        if hasattr(self, 'results'):
            available = list(self.results.keys())
            print(f"📋 사용 가능한 시뮬레이션 결과: {available}")
            for sim_type in available:
                result_keys = list(self.results[sim_type].keys())
                print(f"   • {sim_type}: {result_keys}")
        else:
            print("❌ 아직 실행된 시뮬레이션이 없습니다.")

