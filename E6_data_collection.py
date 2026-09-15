"""
데이터 수집 (scripted opponent 검증용)
    - n_episodes, max_steps : CLI로 조절
    - opp_type_idx ~ discrete(aggressive/conservative/neutral) : 매 에피소드 랜덤
    - ego_policy 랜덤 믹스 : 40% 랜덤 candidate / 40% 휴리스틱(중앙선+충돌회피) / 20% 공격적(최대 진행량)
    - 한 "decision point"마다 candidate를 하나 골라 T스텝(Generation.horizon) 그대로 실행하면서
      그동안 실제로 관측된 상대의 (Δs, e_lat_opp) 궤적을 target으로 기록한다.
    - 저장은 에피소드 단위 → train/val 분할도 에피소드 단위 (스텝 단위로 자르면 정보 누수)
"""

