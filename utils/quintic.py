import numpy as np



# [Generation] 5차 다항식 (General Quintic Polynomial) 관련 함수 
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

def evaluate_quintic(coeffs, t):
    a5,a4,a3,a2,a1,a0 = coeffs
    return a5*t**5 + a4*t**4 + a3*t**3 + a2*t**2 + a1*t + a0