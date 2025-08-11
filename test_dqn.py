# 학습이 완료된 DQN 모델을 사용해 CartPole-v1 환경에서
# (1) 화면 시연(human render) 및 (2) 동영상 저장(video record)을 수행하는 코드

import os
import gymnasium as gym
import torch
import numpy as np
from agent import DQNAgent  # 학습에 사용한 DQNAgent 클래스 불러옴

# ===== 설정 값 =====
MODEL_PATH = "dqn_cartpole_success.pth"   # 불러올 모델 가중치 경로
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU 사용 가능 시 CUDA, 아니면 CPU -> 로컬에서 실행할 때는 CPU로
NUM_GREEDY_EPISODES = 3                    # 평가 시 그리디(ε=0) 모드로 실행할 에피소드 수
SAVE_VIDEO = True                          # True일 경우 동영상 저장 실행
VIDEO_DIR = "videos"                       # 동영상 저장 폴더
# ==================

def _load_state_dict_compat(model, state_dict):
    """
    모델 가중치를 불러올 때, 저장된 key 이름이 현재 모델 구조와 다른 경우를 맞춰주는 함수
    - 과거 버전: fc1/fc2/fc3 레이어 이름 사용
    - 현재 버전: net.0/net.2/net.4 형태 사용
    """
    keys = list(state_dict.keys())
    
    # 1) 저장본이 fc1/fc2/fc3 구조일 경우 → net.* 형태로 매핑 후 로드
    if any(k.startswith("fc1") for k in keys):
        mapped = {
            "net.0.weight": state_dict["fc1.weight"],
            "net.0.bias":   state_dict["fc1.bias"],
            "net.2.weight": state_dict["fc2.weight"],
            "net.2.bias":   state_dict["fc2.bias"],
            "net.4.weight": state_dict["fc3.weight"],
            "net.4.bias":   state_dict["fc3.bias"],
        }
        model.load_state_dict(mapped, strict=False)
    else:
        # 2) 저장본이 net.* 형태일 경우 → 그대로 로드
        model.load_state_dict(state_dict, strict=True)

def make_agent(env, model_path, device):
    """
    환경(env)에 맞는 DQNAgent 생성 및 학습된 가중치 로드
    """
    state_dim = env.observation_space.shape[0]  # 상태 차원 수
    action_dim = env.action_space.n             # 행동 개수
    
    agent = DQNAgent(state_dim, action_dim, device)  # 에이전트 생성
    sd = torch.load(model_path, map_location=device) # 모델 가중치 로드
    _load_state_dict_compat(agent.policy_net, sd)    # 호환성 맞춰 가중치 로드
    agent.update_target()                            # target_net ← policy_net 복사
    agent.epsilon = 0.0  # 평가 모드(탐험 없음, 완전 그리디)
    return agent

def run_episode(env, agent):
    """
    주어진 에이전트와 환경에서 한 에피소드를 실행하고 총 보상을 반환
    """
    s, _ = env.reset()  # 환경 초기화 (상태, 정보 반환)
    total = 0.0
    while True:
        a = agent.select_action(s)          # 행동 선택 (ε=0 → 탐험 없음)
        s, r, d, t, _ = env.step(a)         # 환경 진행
        total += float(r)                   # 보상 누적
        
        if d or t:  # 종료 조건(환경 종료 또는 타임아웃)
            break
    return total

def test_human_render(model_path):
    """
    화면에 시각적으로 환경을 보여주는 모드(render_mode='human')로 1회 실행
    """
    env = gym.make("CartPole-v1", render_mode="human")  # human 모드로 환경 생성
    agent = make_agent(env, model_path, DEVICE)
    R = run_episode(env, agent)
    env.close()
    print(f"[HUMAN] Episode Reward = {R:.1f}")   

def test_and_record_video(model_path, episodes=3, outdir="videos"):
    """
    평가를 진행하며 매 에피소드 영상을 mp4로 저장
    """
    os.makedirs(outdir, exist_ok=True)
    
    # rgb_array 모드로 생성 후 RecordVideo 래퍼로 감싸서 동영상 저장
    base_env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(
        base_env,
        video_folder=outdir,
        episode_trigger=lambda ep: True,   # 모든 에피소드 저장
        name_prefix="cartpole_dqn"
    )
    
    agent = make_agent(env, model_path, DEVICE) # DQN 에이전트 생성

    scores = []# 에피소드별 보상을 저장할 리스트
    for ep in range(episodes):
        R = run_episode(env, agent)
        scores.append(R)
        print(f"[VIDEO] Ep {ep} Reward = {R:.1f}")# 에피소드 보상 출력

    env.close()
    print(f"[VIDEO] mean={np.mean(scores):.1f}, min={np.min(scores):.1f}, max={np.max(scores):.1f}")
    print(f"→ 동영상은 '{outdir}/' 폴더에 mp4로 저장됩니다.")

if __name__ == "__main__":
    # 1) 모델 가중치 존재 여부 확인
    assert os.path.exists(MODEL_PATH), f"모델 파일이 없음: {MODEL_PATH}"
    
    # 2) 화면 시연 1회 실행
    test_human_render(MODEL_PATH)
    
    # 3) 동영상 저장 실행
    if SAVE_VIDEO:
        test_and_record_video(MODEL_PATH, episodes=NUM_GREEDY_EPISODES, outdir=VIDEO_DIR)
