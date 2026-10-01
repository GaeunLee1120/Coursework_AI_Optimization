# acados 전환 검토 — 현재 Research_02 코드 기준

검토일: 2026-10-01. 기준: HEAD 3ed3d1a + 현재 작업 트리 수정사항.
이 문서는 구현 설계와 검증 계획이다. acados 설치/컨트롤러 이전/폐루프 성능 검증을 완료했다는 뜻은 아니다.
검토 환경의 CasADi는 3.6.7이며 acados_template은 설치되어 있지 않았다.
기존 실행 코드와 데이터는 이 검토에서 변경하지 않았다.

**1. 전환 목표를 먼저 명확히 해야 한다.**

검증할 대상은 (a) 최적화 문제의 수학적 의미, (b) solver가 반환한 해의 품질,
(c) 그 해를 반복 적용하는 실제 주행과 학습 데이터 품질이다.
같은 비선형 문제를 두 solver가 풀어도 다른 국소해를 선택할 수 있다.
따라서 모든 조향값과 궤적이 비트 단위로 같다는 보장은 하지 않는다.

FORCESPRO 라이선스가 없어도 기존 Python/CasADi의 비용·동역학·제약식은 평가할 수 있다.
실제로 이번 검토에서 solver 생성/실행 없이 MPCC의 내부 식을 추출하여 평가했다.
다만 FORCESPRO와 동일한 상태에서 얻는 실제 최적화 해 비교는 유효한 기존 실행 환경이나 저장된 해가 필요하다.
현재의 후보 없는 624개 rollout은 그 비교 기준으로 쓸 수 없다.

백업 trainingData_backup_20261001_083312에는 303개 파일이 있다.
표본 두 개는 상태 189개, 201개가 있는 SimData였다.
이는 기존 주행의 참고 자료이나 Generation 후보가 없고 solver 파라미터/초기 추정 전체가 보존되지 않아
현재 후보 조건부 MPCC의 정확한 동등성 기준은 아니다.

**2. 실제 파일과 변경 위치**

아래 경로는 gp-opponent-prediction-models/ 기준이다.

| 파일 | 현재 위치/역할 | 전환 작업 |
|---|---|---|
| barcgp/controllers/MPCC_H2H_approx.py | 148 initialize, 173 step, 296 solve, 446 load, 511~704 수학식, 707~795 FORCES 빌드 | 수학식을 solver와 분리하고 acados로 연결. 기존 public 메서드와 VehiclePrediction 계약 유지. |
| barcgp/controllers/NL_MPC.py | 120 solve, 220~291 식, 294~435 빌드 | NLMPC baseline도 이전. 실제 terminal cost Q_f와 N+1 state 유지. |
| barcgp/controllers/utils/controllerTypes.py | 56 NLMPCParams, 275 MPCCApproxFullModelParams | 새 backend 설정, iteration/tolerance/cache 설정, 이름 기준 bounds 매핑 추가. 기존 n=11과 state_ub 길이 10의 차이에 주의. |
| barcgp/h2h_configs.py | 15 rebuild, 47/82/117 MPCC, 154 NLMPC | FORCES solver_dir 교체. dt, 비용, 차량 한계는 버전으로 기록. 상대 Q_xref=0의 의미를 별도 결정. |
| barcgp/dynamics/models/dynamics_models.py | 170 RK4, 184 full model, 289 parameterized RK4, 302 precompute, 437 CL model | 실제 호출되는 RK4 식을 연결. 트랙 파라미터 크기 5 고정을 일반화. NLMPC의 track가 바뀔 때 올바른 곡률을 쓰도록 보장. |
| barcgp/common/tracks/radius_arclength_track.py | 99 dynamic curvature, 566 symbolic local_to_global, 611 numerical local_to_global | 전체 트랙 기준점을 받을 수 있게 symbolic shape 일반화. wrap, 곡률·경계 정의 검증. |
| barcgp/prediction/trajectory_predictor.py | 25 NL_MPC import, 241 NLMPCPredictor, 333 부근 MDNPredictor | 새 NLMPC 연결, 실패 status 검사, 오래된 예측을 정상 출력으로 반환하지 않게 처리. MDN의 현재점/미래점 계약 검증. |
| barcgp/common_control.py | 27 run_pid_warmstart, 66~81 state 확장 | PID 출력을 새 solver state/previous-input에 정확히 매핑. 컨트롤러 adapter에서 매핑하면 함수 변경은 줄일 수 있음. |
| scripts/gen_training_data.py | 68 main, 105 runSimulation | build를 pool 시작 전에 한 번 수행, worker별 solver 인스턴스, seed/시나리오 저장, 실패 기록, 유효 후보·정답 확인, run별 출력 경로. |
| scripts/mdn_run_sim.py | 48 main, 180~197 두 차량 step | 두 controller 연결, 성공 여부와 잔차 처리, 예측 시각/길이 유지, 실패 원인 기록. |
| scripts/mdn_gen_evaluation_data.py | 46 predictors, 89 simulation | 두 MPCC와 NLMPC baseline 전부 연결, 모든 예측기에 같은 backend 적용, 실패도 결과로 기록. |
| scripts/mdn_postprocess_data.py | 639 mdn_main, 690 summary | 기존 승률/충돌률에 수렴 실패·완주·잔차·시간 추가. 성공 파일만 선택해 평가하는 편향 방지. |
| barcgp/common/utils/scenario_utils.py | 96 SimData, 105 MDNSimData, 112 EvalData | backend/설정 hash/status/timing metadata 추가 또는 별도 sidecar 사용. pickle 호환성 고려. |
| scripts/original/run_sim.py, scripts/original/gen_evaluation_data.py | 기존 GP 실행 경로 | 동일 클래스/호출 계약을 보존하면 import 변경은 불필요할 수 있음. 전체 동작 점검과 오래된 GP import 경로 확인 필요. |
| barcgp/controllers/abstract_controller.py | 51 install | 기존 이동·삭제 기반 FORCES 설치 함수를 새 backend에서 호출하지 않게 함. 독립 cache helper를 사용하면 이 파일 수정은 선택 사항. |
| setup.py, scripts/install.sh, README.md | 설치 | acados 소스/버전 고정, CMake 빌드, acados_template, 공유 라이브러리 경로, CasADi/Python 호환 조합 기록. |

추천 신규 파일:
- controllers/mpcc_problem.py, controllers/nlmpc_problem.py: 비용/동역학/제약식 정의.
- controllers/acados_backend.py: 빌드 캐시, set/get, status/잔차 변환.
- 검증 스크립트: 식 비교, 고정 입력 OCP 비교, 폐루프 비교, 데이터 검사.
기존 클래스 안에 전부 구현할 수도 있지만, 식을 따로 두어야 solver 없이 검증하기 쉽다.
파일 수는 이 구조 선택에 따라 달라지므로 앞서 제시된 11개를 확정 변경 파일 수로 보아서는 안 된다.

**3. MPCC 수학식의 구체적인 매핑**

현재 차량 상태 q는 9차원이다.
q = [vx, vy, yaw_rate, X, Y, psi, e_psi, s, e_y].
MPCC는 theta와 s_prev를 추가해 11차원 상태를 사용한다.
제어는 [a, delta, v_proj]이고 이전 제어 3개 및 두 collision 변수까지 포함하여
FORCES의 한 stage 결정변수 z는 19개이다. 런타임 파라미터 p는 61개이다.

acados 초기 구현은 다음과 같이 잡을 수 있다.

X_ac = [q(9), theta, s_prev, u_prev(3)]  # 14 states
U_ac = [a, delta, v_proj, sigma, epsilon]  # 5 controls/auxiliary variables

sigma, epsilon은 물리적 액추에이터가 아니라 stage별 최적화 변수다.
기존 z와의 대응:
z = [X_ac[:11], U_ac[:3], X_ac[11:14], U_ac[3:5]].

상태 전이는 기존 stage_equality_constraint와 동일하게 다음을 구성한다.

q_next = F_RK4(q, [a, delta], track)
theta_next = theta + dt * v_proj
s_prev_next = q.s
u_prev_next = [a, delta, v_proj]

acados의 disc_dyn_expr에 이 식을 제공하고 DISCRETE 동역학을 사용한다.
물리 모델의 단순화나 tire force 교체는 이식에 필요하지 않다.

현재 실제 호출은 dt=0.1, M=10의 RK4다.
모델 설정의 discretization_method 기본값은 euler여서 model.fd/model.fd_f를 그대로 선택하면
현재 controller가 직접 호출하는 f_d_rk4/f_d_rk4_forces와 달라질 수 있다.
검토 표본에서 그 두 적분법의 한 스텝 상태 차이는 0이 아니었다.
이전 설계는 실제 호출 함수를 기준으로 고정한다.

초기조건은 [현재 q, 현재 s, 현재 s, 직전 제어]를 고정한다.
현재 u_prev 갱신은 MPCC_H2H_approx.py:439에 존재한다. 이것을 삭제하거나 현재 최적화 변수와 혼동하면 안 된다.
warmstart의 입력 첫 행은 초기조건이 아니라 초기 추정이며, 초기조건 제약과 구분한다.

**4. MPCC의 비용·제약에서 반드시 보존할 의미**

기존 비용은 대략 다음 항들의 합이다. 각 항의 정확한 부호·stage 파라미터는 원식을 따른다.

Qc * e_cont^2 + Ql * e_lag^2
+ R_d * a^2 + R_delta * delta^2
+ R_d * (a-a_prev)^2 + R_delta * (delta-delta_prev)^2
- Q_theta * v_proj_prev * dt
+ Q_xref/(1+xref_scale)^2 * (-e_cont-xref)^2
+ collision-variable penalties
+ Q_vmax * max(vx-vsoft,0)^2
+ Q_ts * max(abs(e_cont)-(half_width-widthcar),0)^2.

xref=-20일 때 reference 비용을 끄는 조건, obstacle 비활성/분산 0 조건을 보존한다.
progress 보상은 현재 v_proj가 아니라 v_proj_prev에 걸려 있다.
Q_cs 및 l_cs는 stage k에서 1/(1+2*k)로 줄어든다.

첫 이식은 EXTERNAL 비용으로 원래 scalar 식을 제공하는 것이 비교하기 쉽다.
acados의 stage 비용 기본 시간 스케일링을 그대로 두면 원식의 단순 합과 다르다.
기존 비용 합과 맞도록 stage scaling을 명시적으로 맞춘다.
특히 NLMPC는 실제 terminal 비용이 있어 path 비용만 dt배 되는 차이가 해를 바꿀 수 있다.
least squares로 바꿀 때는 1/2 계수도 고려해야 한다.
Hessian/regularization/globalization은 해법 설정이며 비용 가중치를 대신 바꾸는 수단으로 사용하지 않는다.

현재 MPCC nonlinear_ineq의 첫 두 값은 실제 트랙 제약이 아니라 상수 -1, +1이다.
현재 설정의 x_tran bounds도 무한대이므로 트랙 이탈은 위 비용이 주로 억제한다.
acados에서 새 hard lane bound를 바로 추가하면 원래 최적화 문제와 달라진다.

collision 변수의 범위:
0 <= sigma <= 1, 0 <= epsilon <= 15.
이 변수는 장애물 타원의 축 길이 a,b 내부에 들어간다.
acados 기본 slack으로 h(x,u)+s >= 1처럼 바꾸는 것은 같은 수학식이 아니다.
초기에는 별도 stage 변수로 두어 4개 원/타원 충돌 제약 i_j >= 1을 그대로 보존한다.
선택한 Hessian 정책과 함께 sigma/epsilon의 비선형 미분도 검사한다.

입력 변화율 제약은
rate_min * dt <= u_k - u_prev_k <= rate_max * dt
이며 v_proj 차원도 포함된다. 이것을 가속도의 시간 미분으로 다시 해석해 dt를 두 번 적용하지 않는다.
물리 상태 bounds 10개, 추가 s_prev bound 1개, 이전 제어 bounds 3개를 명시적으로 재조립해야 한다.
현재 state_ub 길이가 n=11과 같다고 가정하면 차원이 맞지 않는다.

**5. Horizon의 의미가 다르다.**

FORCES MPCC SymbolicModel(10)은 z_0,...,z_9의 10 stage와 9개 stage 간 동역학 관계다.
출력 상태는 현재점부터 10개이고, 마지막 stage에도 입력·collision 변수가 있다.
acados의 N_horizon=10은 10개 interval과 11개 state node다.
기존 MPCC를 표준 N=10 OCP로 단순 옮기면 종단 상태/비용/제약을 추가하는 실수가 생길 수 있다.

동등한 구성 예:
- acados의 stage 0~9 비용/변수/제약을 기존 10 stage에 대응한다.
- stage 0~8에는 실제 동역학을 둔다.
- 마지막 연결은 X_10=X_9인 보조 identity 전이로 두고,
  X_10에는 비용과 bounds/추가 제약을 두지 않는다.
- 마지막 identity는 별도 phase 또는 stage parameter로 선택하는 discrete map으로 구현할 수 있다.
- 보조 X_10을 제거하면 기존 stage 0~9의 수학 문제가 남는지 확인한다.
- VehiclePrediction에는 원래 10개 state와 10개 control 순서를 반환한다.

이는 제안하는 호환 구성이고 아직 acados에서 구현/검증한 결과가 아니다.
NLMPC는 원래 N+1 stage, N개 실제 전이와 Q_f 종단 비용이 있으므로 별도 매핑한다.
NLMPC의 acados state는 [q_CL(6), u_prev(2)]인 8차원으로 시작할 수 있다.
현재 설정은 slack=False이며 선택적인 soft lane 모드까지 지원할 경우
종단 slack까지 포함한 비용과 공유 slack 의미를 따로 옮겨야 한다.

**6. 동역학과 트랙은 어떻게 바꾸는가**

Full bicycle model의 Pacejka force, 질량, yaw inertia, wheelbase, drag는 그대로 쓴다.
Frenet 부분은 다음 식이다.

ds/dt = (vx*cos(e_psi) - vy*sin(e_psi)) / (1 - e_y*kappa(s))
de_y/dt = vx*sin(e_psi) + vy*cos(e_psi)
de_psi/dt = yaw_rate - kappa(s)*ds/dt.

acados가 요구하는 것은 이 식을 symbolic model로 연결하는 것이다.
초기에 RK4 전체 CasADi 식을 재사용하여 integrator 차이를 통제한다.
분모가 0에 접근하는 영역, zero-speed atan2 영역, 곡률 경계의 미분은 별도 점검한다.

단, 기존 5개 keypoint 제한은 실제로 검토가 필요한 문제다.
이번 실측에서는 한 chicane의 현재 s=5.128874에서 future s=6.568874를 평가할 때,
controller가 선택한 keypoint window의 마지막 s는 6.303741이었다.
그 window로 계산한 값은 전체 트랙과 비교하여 좌표 성분 최대 0.054353m,
곡률 1.566123 1/m 차이를 보였다.
이는 지점별 수학식 평가이며, 실제 solver가 그 궤적을 선택했다는 증거는 아니다.

권장 구현:
- 우선 전체 트랙 keypoints를 쓰는 CasADi 표현으로 물리 지도와 일치시킨다.
- symbolic keypoint 수를 고정 5에서 파라미터화한다.
- curve/chicane별 전체 keypoint 수에 맞춰 solver를 캐시하거나,
  검증된 padding 규칙과 유효 segment 수로 일정 최대 크기를 사용한다.
- local_to_global, curvature, full/CL dynamics가 같은 트랙 표현을 공유한다.
- s 자체는 lap 누적값을 보존하고, 지도 조회할 때만 [0,L)로 wrap한다.
- s와 가상 progress theta 양쪽의 조회 범위를 테스트한다.
- 연산 최적화를 위해 다시 window를 사용하려면 예측 구간 전체를 덮는다는 검증이 필요하다.

전체 트랙으로 바꾸는 것은 기존 5-keypoint 근사를 수정하는 것이기도 하다.
이 차이를 backend 변경 효과로 오해하지 않도록, 원래 5-point 문제와 전체 트랙 문제를
각각 수학적으로 검증하고 실험 기록에 모델 버전을 남긴다.
초기부터 spline으로 바꾸는 것은 필수 사항이 아니다.
곡률 불연속/piecewise 경계 때문에 SQP 수렴 문제가 확인되면, smoothing은 별도의 모델 변경으로 검증한다.

CL model은 현재 track curvature를 인스턴스에 고정한다.
다른 시나리오에 같은 생성 solver를 재사용하려면 곡률/트랙을 런타임 파라미터로 전달해야 한다.
그렇지 않으면 track hash별로 solver를 생성하고 올바른 모델을 로드해야 한다.

DynamicsSimulator는 원래 물리 시뮬레이터로 사용할 수 있다.
그 step은 RK4 후 local_to_global_typed로 좌표를 다시 맞추므로,
최적화의 raw RK4 출력과 simulator 최종 state를 비교할 때 좌표 재계산 과정까지 구분한다.

**7. 주행 의미에 영향을 주는 기존 설정과 연결 문제**

- 상대 mpcc_tv_params.Q_xref=0이다. 정책 함수가 only_left/only_right의 xref를 바꿔도
  횡방향 reference 비용에는 영향이 없다. blocking 플래그에 따른 obstacle 처리 영향은 별도다.
  네 이름이 네 가지 충분히 다른 상대 행동을 만든다고 현재 설정만으로 보장할 수 없다.
  이를 수정할 경우 새 행동 데이터 생성 정책으로 버전을 기록하고 MDN을 학습해야 한다.
- ego 후보 추종은 xref 비용과 speed 상한 비용으로 연결된다.
  후보 s/횡좌표를 정확히 실행한다는 보장이 없으므로 실제 ego 궤적과 후보의 추종 오차를 측정한다.
- step은 상대 VehicleState.p.s도 lap에 맞게 변경한다.
  solver A/B 비교는 같은 객체를 순서대로 넘기지 말고 입력 snapshot을 각각 복사한다.
- warmstart 마지막 theta/s_prev에 기존 TODO가 있으므로 초기 추정 변경의 영향을 따로 기록한다.
- MDN dt=0.1, history=10, H=12와 MPCC N=10은 역할이 다르다.
  새 solver를 붙이면서 H=N으로 통일하지 않는다.
- MPCC 예측은 현재점 포함, Generation 후보는 t+dt부터 H개이다.
  MDN 정답은 tar_states[t+1:t+1+H]이며 NLL은 실제 선택 후보에 대해서만 계산한다.
- 차체 크기가 optimizer(0.36,0.2), 평가(0.26,0.173), Generation(width=0.173)에서 다르다.
  기존 기준을 명시하고 모델 수정 여부를 별도로 판단한다.
- Generation emergency flag 처리, solver 실패 후 stale prediction, 짧은 종료 horizon의 mask를 점검한다.

**8. 검증은 다음 순서로 수행한다.**

| 단계 | 고정 입력/검사 | 통과 시 말할 수 있는 것 |
|---|---|---|
| 환경·빌드 | acados 버전 고정, 기본 예제, worker별 인스턴스, 중복 build 방지 | 실행 환경이 준비됨 |
| 식의 동등성 | 기존 source f,c,h와 새 식을 동일 q/u/p/slack에서 평가; Jacobian/Hessian 및 bounds/초기·종단식 비교 | 원래 문제를 옮긴 부분의 수학적 의미가 일치함 |
| 지도·동역학 | 전체 지도 vs solver 지도; keypoint 전후/음수 s/lap 경계; RK4 동일성; 곡률 분모·유한성 | solver가 의도한 차량과 지도를 사용함 |
| 한 번의 OCP | 고정 state, 상대 예측, 후보, 정책, 이전 제어, warmstart를 동일하게 공급 | 최적화 결과의 품질을 비교할 수 있음 |
| 폐루프 | 저장된 동일 초기 시나리오, 같은 simulator, 같은 policy/controller 설정으로 반복 주행 | 통제된 시나리오 집합에서 동작과 성능을 평가함 |
| 데이터·MDN | 유효 후보와 실제 미래 있음, 시간 간격, mask/인덱스, train/val 분리, 추종 오차 | 생성 결과가 MDN 학습 계약을 충족함 |

식의 동등성 검사는 임의 z를 넣어도 가능하며 solver 라이선스를 요구하지 않는다.
기존 함수를 frozen reference로 보관하고 새 구현과 독립적으로 비교해야 한다.
새 함수의 출력을 그 함수 자신과 비교하는 테스트는 검증이 아니다.
smooth 구간에서 함수값 약 1e-9 수준의 절대+상대 오차,
미분값 약 1e-6 수준을 초기 목표로 삼을 수 있으나 각 변수 단위/스케일에 맞춰 결정한다.
nonsmooth 경계는 좌우 값과 유한성을 검사하며 중앙차분 미분 일치를 요구하지 않는다.

실제 해는 status뿐 아니라 다음을 계산한다.
- max dynamics defect: max_k ||X_(k+1)-F(X_k,U_k,p_k)||.
- 입력/상태 bounds와 collision/rate 제약 최대 위반.
- 목적함수 항별 값, first control 차이, 예측 위치 차이.
- stationarity/equality/inequality/complementarity residuals.
- 실행 시간, 반복 횟수, QP 실패 원인.

초기 offline 검증은 full SQP와 명시한 수렴 허용치로 시작한다.
FORCES 소스의 1e-4 수준 허용치를 참고할 수 있지만 양 solver의 residual 스케일 정의는 확인해야 한다.
SQP_RTI와 실시간 최적화는 full SQP 검증 후 추가한다.
실시간 요구라면 ego+상대+predictor 전체가 dt=0.1초 예산에 들어가는지 측정한다.

FORCESPRO를 실행할 수 없을 때는 동일 source에서 CasADi/IPOPT 기준 문제를 구성할 수 있다.
IPOPT는 독립 해법으로 새 acados 문제의 비용·feasibility·local solution을 교차 확인하는 용도다.
이는 FORCESPRO가 선택할 해와 완전히 같다는 증명이 아니다.
여러 초기 추정으로 풀고, 서로 다른 회피 경로의 비슷한 비용 해를 구분한다.

폐루프에서는 상태 RMSE뿐 아니라 완주율, 충돌률, 트랙 이탈률,
후보 추종 오차, 제어 변화율, 수렴 실패율, 주행시간과 진척을 비교한다.
같은 seed만으로 충분하지 않을 수 있으므로 시나리오 파일과 난수 시퀀스를 고정한다.
성공 rollout만 선별하면 실패가 누락되어 성능이 부풀려진다.
허용할 비율 차이는 실험 전에 정하고 신뢰구간과 함께 판단한다.
20개 무충돌만으로 안전성이 증명되는 것은 아니다.

**9. 이번에 실제 수행한 검토와 한계**

acados_migration_probe.json에 수치 출력이 있다.
- 기존 MPCC 함수들을 source에서 분리해 CasADi 평가에 성공했다.
- 두 표본 track의 full-map symbolic/numeric 좌표를 각각 111/115점에서 비교:
  최대 좌표/각도 성분 차이 1.42e-14 / 7.11e-15, nonfinite 0.
- 두 warmstart state에서 기존 RK4와 parameterized RK4 출력 차이 0.
- 같은 표본에서 model.fd(Euler)와 실제 호출 RK4의 최대 상태 성분 차이는
  약 0.321 / 0.324였다. 혼합 단위 state의 최대값으로, 일반 성능 수치가 아니다.
- 표본 비용 gradient와 수치 차분의 최대 절대 차이 약 1.93e-9.
- 5-keypoint window 검사: curve는 표본 범위에서 일치,
  chicane는 forward 1.44m 검사 80점 중 1점에서 불일치.
  4.32m stress 검사에서는 16점 불일치. 최적화된 실제 주행 궤적 검사가 아니다.
- Q_xref=0에서 xref만 변경했을 때 비용 차이 0.
- FORCES 모델의 11 stage NLMPC에서 eq/neq/E 배열 길이는 10임을 확인했다.

위 결과는 소스 기반 이전 설계를 구체화하는 검토다.
acados port의 수렴/성능/주행 동일성을 검증한 결과는 아직 없다.

**10. 구현 진행 시 완료 기준**

1. 현재 수학식을 snapshot으로 고정하고 pure CasADi 함수/검증 fixture를 만든다.
2. MPCC adapter + acados backend를 구현하고 고정 입력 OCP를 통과시킨다.
3. full-track 표현 및 상대 정책 설정에 대한 의도적 변경을 명시한다.
4. NLMPC baseline까지 이전하고 FORCESPRO가 없는 환경에서 import/실행을 확인한다.
5. 단일 시나리오 → 곡선/시케인·4정책 소규모 집합 → 전체 평가로 확대한다.
6. 유효한 MDN 샘플 수와 품질을 확인한 뒤 데이터 생성/학습을 시작한다.

solver 빌드는 메인 프로세스에서 한 번 수행하고 worker는 독립 solver 메모리로 로드한다.
캐시 키에는 backend/버전, 모델·비용·제약 hash, horizon, track parameter schema,
컴파일 설정 등을 포함한다. 예전 FORCES 바이너리 경로를 acados용으로 덮어쓰지 않는다.
rollout 경로는 run_id로 분리하고 실제 파라미터·policy·seed·status·실패 원인을 저장한다.

참고 자료:
- acados Python API: https://docs.acados.org/python_interface/
- acados problem formulation: https://docs.acados.org/problem_formulation/
- acados Hessian/solver developer guide: https://docs.acados.org/developer_guide/
- acados installation: https://docs.acados.org/installation/
- FORCES stage equality structure: https://forces.embotech.com/Documentation/low_level_interface/index.html
- CasADi NLP/IPOPT interface: https://web.casadi.org/docs/
