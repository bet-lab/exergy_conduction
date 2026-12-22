"""
벽체의 선형 열전도 방정식을 한 시간 스텝의 행렬로 바꾸고, 그 행렬로 시간에 따라 온도를 계산합니다.

셀 온도 T와 경계 입력 u는 capacity * dT/dt = -G @ T + g @ u를 만족합니다. u가 한 스텝 안에서 선형으로 변한다고
보면, 시간 적분 방법과 관계없이 한 스텝은 T[n+1] = P @ T[n] + S0 @ u[n] + S1 @ u[n+1]입니다.
"""

from dataclasses import dataclass
import math

import numpy as np
from tqdm import tqdm


@dataclass(frozen=True)
class StepMatrices:
    """한 스텝의 시작 온도와 양 끝 입력에서 온도를 계산하는 행렬: P @ T + S0 @ u_start + S1 @ u_end"""

    P: np.ndarray   # 스텝 시작 온도의 계수, shape (N, N)
    S0: np.ndarray  # 스텝 시작 입력의 계수, shape (N, 입력 수)
    S1: np.ndarray  # 스텝 끝 입력의 계수, shape (N, 입력 수)

    def apply(self, T: np.ndarray, u_start: np.ndarray, u_end: np.ndarray) -> np.ndarray:
        """한 스텝(1차원) 또는 행마다 한 스텝(2차원)의 온도를 계산합니다."""
        return T @ self.P.T + u_start @ self.S0.T + u_end @ self.S1.T


def crank_nicolson(G: np.ndarray, g: np.ndarray, capacity: np.ndarray, dt: float) -> StepMatrices:
    """
    스텝 끝 온도를 계산하는 Crank-Nicolson 행렬을 반환합니다.

    Parameters:
    -----------
    G : np.ndarray
        셀 사이의 열전달률 행렬 [W/m2K], shape (N, N)
    g : np.ndarray
        입력마다 각 셀에 들어오는 열류의 계수, shape (N, 입력 수)
    capacity : np.ndarray
        단위 면적당 셀 열용량 [J/m2K], shape (N,)
    dt : float
        시간 간격 [s]
    """
    dt = float(dt)
    N = len(G)
    storage = np.diag(2 * capacity)
    PS = np.linalg.solve(storage + dt * G, np.hstack((storage - dt * G, dt * g)))
    return StepMatrices(PS[:, :N], PS[:, N:], PS[:, N:])


def exact(inverse: np.ndarray, g: np.ndarray, capacity: np.ndarray, dt: float) -> tuple[StepMatrices, StepMatrices]:
    """
    시간 적분 오차가 없는 행렬 두 개, 스텝 끝 온도와 스텝 동안의 평균 온도를 계산하는 행렬을 반환합니다.

    입력 u의 정상상태 온도는 steady @ u입니다. 온도와 정상상태의 차이는 시정수마다 독립된 지수함수로 줄어들고,
    phi1과 phi2는 그 지수함수와, 스텝 안에서 선형으로 변하는 u의 영향을 적분한 계수입니다.

    G 대신 G의 역행렬에서 시정수를 구합니다. 얇은 금속과 단열재가 함께 있으면 시정수가 10**14배 넘게 다르고,
    고윳값은 가장 큰 값에 비례하는 반올림 오차를 갖습니다. G에서는 느린 시정수가 그 오차에 묻혀 평형인 벽에
    열이 생깁니다. 역행렬에서는 이미 정상상태인 빠른 시정수만 부정확해지므로 결과가 달라지지 않습니다.

    Parameters:
    -----------
    inverse : np.ndarray
        crank_nicolson에 넣는 G의 역행렬 [m2K/W], shape (N, N)
    g, capacity, dt
        crank_nicolson과 같음
    """
    root = np.sqrt(capacity)
    time_constant, V = np.linalg.eigh(root[:, None] * inverse * root)
    x = np.full(len(root), np.inf)  # 반올림으로 0 이하가 된 시정수는 즉시 정상상태가 되는 것으로 봄
    np.divide(float(dt), time_constant, out=x, where=time_constant > 0)
    decay, phi1, phi2 = ((V / root[:, None] * f) @ (V.T * root) for f in (np.exp(-x), *_phi_functions(x)))
    steady = inverse @ g
    return (
        StepMatrices(decay, (phi1 - decay) @ steady, steady - phi1 @ steady),
        StepMatrices(phi1, steady/2 - (phi1 - phi2) @ steady, steady/2 - phi2 @ steady),
    )


def _phi_functions(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    x >= 0에서 phi1 = (1 - exp(-x))/x, phi2 = (1 - phi1)/x를 계산합니다.
    x가 작으면 뺄셈에서 유효숫자를 잃으므로 급수 phi_k = sum((-x)**j / (j+k)!)를 씁니다.
    """
    small = x < 0.1
    tiny, safe = np.where(small, x, 0.0), np.where(small, 1.0, x)

    def series(k: int) -> np.ndarray:
        """x < 0.1에서 배정밀도로 수렴하는 항까지 더합니다."""
        return sum((-tiny)**j / math.factorial(j + k) for j in range(9))

    phi1 = np.where(small, series(1), -np.expm1(-safe) / safe)
    phi2 = np.where(small, series(2), (1 - phi1) / safe)
    return phi1, phi2


def march(step: StepMatrices, u: np.ndarray, T_init: float) -> np.ndarray:
    """
    초기 온도에서 시작해 모든 시각의 셀 온도를 계산합니다.

    Parameters:
    -----------
    step : StepMatrices
        스텝 끝 온도를 계산하는 행렬
    u : np.ndarray
        시각마다의 입력, shape (tN, 입력 수)
    T_init : float
        초기 온도 [K]

    Returns:
    --------
    np.ndarray
        셀 온도 [K], shape (tN, N). 첫 행은 초기 온도
    """
    from_inputs = u[:-1] @ step.S0.T + u[1:] @ step.S1.T
    T = np.full((len(u), len(step.P)), T_init)
    for n in tqdm(range(len(from_inputs))):
        T[n+1] = step.P @ T[n] + from_inputs[n]
    return T
