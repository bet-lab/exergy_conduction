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


def exact(K: np.ndarray, capacity: np.ndarray, dt: float) -> tuple[StepMatrices, StepMatrices]:
    """
    시간 적분 오차가 없는 행렬 두 개, 스텝 끝 온도와 스텝 동안의 평균 온도를 계산하는 행렬을 반환합니다.
    입력 u는 왼쪽과 오른쪽 경계 온도입니다.

    경계 온도 u의 정상상태 온도는 steady @ u입니다. 온도와 정상상태의 차이는 모드마다 다른 속도로 줄어드는
    지수함수이고, phi1과 phi2는 그 지수함수와, 스텝 안에서 선형으로 변하는 u의 영향을 적분한 계수입니다.

    Parameters:
    -----------
    K : np.ndarray
        왼쪽 경계, 셀, 오른쪽 경계 순서로 이웃한 두 점 사이의 열전달률 [W/m2K], shape (N+1,)
    capacity, dt
        crank_nicolson과 같음
    """
    rates, to_modes, to_cells = _modes(K, capacity)
    x = rates * float(dt)
    decay, phi1, phi2 = ((to_cells * f) @ to_modes for f in (np.exp(-x), *_phi_functions(x)))
    steady = _steady_state(K)
    return (
        StepMatrices(decay, (phi1 - decay) @ steady, steady - phi1 @ steady),
        StepMatrices(phi1, steady/2 - (phi1 - phi2) @ steady, steady/2 - phi2 @ steady),
    )


def _modes(K: np.ndarray, capacity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    경계 온도가 0일 때 서로 영향을 주지 않고 exp(-rates * t)로 줄어드는 온도 분포(모드)를 구합니다.

    감쇠 속도는 G를 열용량의 제곱근으로 양쪽에서 나눈 행렬의 고윳값입니다. 고윳값을 직접 구하지 않고 그 제곱근인
    특이값을 구합니다. 얇은 금속과 단열재가 함께 있어 감쇠 속도가 10**14배 다르면, 고윳값을 직접 구할 때는 느린
    모드가 반올림 오차에 묻히지만 특이값은 10**7배만 달라서 느린 모드의 유효숫자가 남습니다.

    Returns:
    --------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        rates [1/s], shape (N,)와, 셀 온도를 모드의 크기로 바꾸는 행렬, 모드의 크기를 셀 온도로 바꾸는 행렬, shape (N, N)
    """
    root = np.sqrt(capacity)
    difference = np.diff(np.eye(len(capacity) + 2), axis=0)[:, 1:-1]  # 경계 온도가 0일 때 이웃한 두 점의 온도 차
    _, singular, modes = np.linalg.svd(np.sqrt(K)[:, None] * difference / root, full_matrices=False)
    return singular**2, modes * root, modes.T / root[:, None]


def _steady_state(K: np.ndarray) -> np.ndarray:
    """왼쪽, 오른쪽 경계 온도 1 K마다의 정상상태 셀 온도, shape (N, 2)를 직렬 열저항의 비로 계산합니다."""
    R_from_left, R_from_right = np.cumsum(1/K)[:-1], np.cumsum(1/K[::-1])[-2::-1]
    return np.column_stack((R_from_right, R_from_left)) / np.sum(1/K)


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


def repeating_state(K: np.ndarray, capacity: np.ndarray, dt: float, u: np.ndarray, method: str) -> np.ndarray:
    """
    한 주기의 입력이 끝없이 반복될 때의 셀 온도를 계산합니다. 주기의 시작 온도와 끝 온도가 같습니다.

    셀 온도와 정상상태의 차이 V = T - steady @ u는 모드마다 V[n+1] = p * V[n] - a * (u[n+1] - u[n])을 만족합니다.
    x가 감쇠 속도와 dt의 곱일 때 Crank-Nicolson은 p = (2 - x)/(2 + x), a = 2/(2 + x)이고, 정확한 적분은
    p = exp(-x), a = phi1입니다. 입력을 주기의 사인파로 나누면 한 스텝에 z배가 되는 사인파의 답은
    V = -a * (z - 1)/(z - p) * u입니다. 평균(z = 1)에서는 V가 0이므로 온도의 평균은 정상상태와 같습니다.

    주기를 따라 온도를 차례로 계산하거나 연립방정식을 풀지 않습니다. 그 방법은 얇은 금속이나 아주 느린 벽에서
    스텝마다 생기는 반올림 오차를 쌓거나 키웁니다.

    Parameters:
    -----------
    K, capacity, dt
        exact와 같음
    u : np.ndarray
        주기의 양 끝을 모두 포함한 시각마다의 경계 온도, shape (M+1, 2). 첫 행과 마지막 행이 같아야 함
    method : str
        "crank-nicolson" 또는 "exact". 같은 방법의 march가 다가가는 상태를 계산함

    Returns:
    --------
    np.ndarray
        셀 온도, shape (M+1, N)
    """
    rates, to_modes, to_cells = _modes(K, capacity)
    steady = _steady_state(K)
    M = len(u) - 1
    x = rates * float(dt)
    half_turn = np.pi * np.arange(1, M//2 + 1)[:, None] / M  # 주기에 k번 반복되는 사인파가 한 스텝에 도는 각의 절반
    if method == "exact":
        z_minus_1 = 2j * np.sin(half_turn) * np.exp(1j * half_turn)
        phi1, _ = _phi_functions(x)
        lag = phi1 * z_minus_1 / (z_minus_1 + x * phi1)
    else:
        turn = 2j * np.sin(half_turn)
        lag = turn / (turn + x * np.cos(half_turn))
        if M % 2 == 0:
            # Crank-Nicolson은 스텝 양 끝 입력의 평균만 쓰므로, 스텝마다 부호가 바뀌는 성분은 온도에 영향이 없음
            sign = np.where(np.arange(M + 1) % 2, -1.0, 1.0)[:, None]
            u = u - sign * (sign * u)[:-1].mean(axis=0)

    spectrum = np.fft.rfft(u[:-1] - u[0], axis=0) @ (to_modes @ steady).T
    spectrum[0] = 0
    spectrum[1:] *= lag
    V = -np.fft.irfft(spectrum, n=M, axis=0) @ to_cells.T
    return u @ steady.T + np.vstack((V, V[:1]))
