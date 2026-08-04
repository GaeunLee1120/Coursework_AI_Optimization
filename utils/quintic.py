import numpy as np

# [Generation] 5차 다항식 (General Quintic Polynomial) 관련 함수 
"Trajectory를 5차 다항식으로 근사하기 위해, 초기 상태와 목표 상태를 기반으로 "
"6개의 계수를 계산하고, 특정 시간에서의 위치를 평가하는 함수들을 정의한다."

def solve_quintic(state0, state_T, T):
    """
    state0, state_T: (pos, vel, acc)
    반환: 6개 다항식 계수
    """
    A = np.array([
        [0,0,0,0,0,1],
        [0,0,0,0,1,0],
        [0,0,0,2,0,0],
        [T**5, T**4, T**3, T**2, T, 1],
        [5*T**4, 4*T**3, 3*T**2, 2*T, 1, 0],
        [20*T**3, 12*T**2, 6*T, 2, 0, 0],
    ])
    b = np.array([state0[0], state0[1], state0[2],
                  state_T[0], state_T[1], state_T[2]])
    return np.linalg.solve(A, b)

# 5차 다항식에 계산해낸 계수들을 적용하여 특정 시간 t에서의 위치를 평가하는 함수 (궤적생성용)
def evaluate_quintic(coeffs, t):
    a5,a4,a3,a2,a1,a0 = coeffs
    return a5*t**5 + a4*t**4 + a3*t**3 + a2*t**2 + a1*t + a0
