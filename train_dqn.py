# train_dqn.py
import random
import csv
import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from agent import DQNAgent  

# ----------------------------
# 재현성 (seed 고정)
# ----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
# 주의: 완전한 재현성은 OS/라이브러리/CUDA 버전에 따라 달라질 수 있음

# ----------------------------
# 학습/평가 하이퍼파라미터
# ----------------------------
EPISODES = 2000                 # 학습 최대 에피소드(하드 캡)
BATCH_SIZE = 128
TARGET_UPDATE_INTERVAL = 5      # 타깃네트워크 동기화 주기(에피소드 단위)

# 훈련 중 주기적 평가(그리디, ε=0)
EVAL_EVERY = 10                  # 몇 에피소드마다 평가할지 (정책 고정 평가)
EVAL_TRIALS = 10                 # 평가 시 에피소드 수(ε=0, argmax)

# 최종 성공/안정 기준  및 조기 중단 규칙 운빨 배제하기 위함.
STOP_MEAN = 495.0                # 평가 평균 ≥ 495
STOP_SUCCESS_RATE = 0.90         # 500점 성공률 ≥ 90%
STOP_STD = 8.0                   # 표준편차 ≤ 8
STABLE_EVALS = 3                 # 위 기준을 연속 몇 번 만족해야 멈추는가 (과적합/우연 방지)

# 플래토==>  최근 평가 평균 변화 거의 없으면 중단 (성능 수렴시 시간 절약하기 위함임.)
PLATEAU_PATIENCE = 5             # 최근 평가 결과 개수 윈도
PLATEAU_DELTA = 1.0              # max-min ≤ 1.0 이면 플래토로 간주

# ----------------------------
# 그리디 평가 함수 (훈련 상태에 영향 X, argmax만)
# ----------------------------
def evaluate_greedy(env, agent, n=10):
    """
    진짜 '그리디'(ε=0)로 n회 평가.
    - 학습 중이더라도 epsilon/optimizer 상태를 건드리지 않음
    - policy_net의 argmax만 사용 (탐색 X)
    반환: 점수 리스트(n개)
    """
    device = agent.device if hasattr(agent, "device") else torch.device("cpu")
    scores = []
    for _ in range(n):
        s, _ = env.reset()
        R = 0.0
        while True:
            # 상태 → 배치 텐서로 변환
            s_t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():  # 평가 시에는 미분 불필요
                q = agent.policy_net(s_t)
                a = int(q.argmax(dim=1).item())  # Q가 최대인 행동 선택
            s, r, d, t, _ = env.step(a)
            R += float(r)
            if d or t:  # done(넘어짐) 또는 truncated(시간 제한 500 도달)
                break
        scores.append(R)
    print(f"[EVAL scores] {scores}")
    return scores

# ----------------------------
# 메인 학습 루프
# ----------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 환경 생성 + 시드 설정
    env = gym.make("CartPole-v1", render_mode=None)
    env.reset(seed=SEED)
    try:
        # 일부 env는 action_space.seed를 지원
        env.action_space.seed(SEED)
    except Exception:
        pass

    # 관측/행동 공간 크기 파라미터화
    state_dim = env.observation_space.shape[0]   # type: ignore
    action_dim = env.action_space.n              # type: ignore

    # 에이전트 초기화 (네트워크/버퍼/탐색 파라미터 내부에서 준비)
    agent = DQNAgent(state_dim, action_dim, device, batch_size=BATCH_SIZE)

    # 로깅/플로팅용 버퍼
    episode_rewards: list[float] = []                         # 에피소드별 원보상 합(그래프용)
    eval_points: list[tuple[int, float]] = []                 # (episode, eval_avg) 표시용
    eval_history: list[tuple[int, float, float, float]] = []  # (ep, avg, success_rate, std)

    # 조기중단 판단을 위한 상태
    stable_hits = 0           # 연속 안정 조건 만족 횟수
    best_eval = -1e9          # 최고 평가 평균 (베스트 모델 저장용)
    first_500_ep = None       # 처음 500 달성한 에피소드 (그래프에 마킹)

    # ============================
    # 학습 에피소드 루프
    # ============================
    for episode in range(EPISODES):
        state, _ = env.reset()
        total_reward = 0.0

        # 1에피소드 rollout
        while True:
            # ε-greedy 행동 선택 (탐색/활용)
            action = agent.select_action(state)

            # 한 스텝 진행
            next_state, reward, done, truncated, _ = env.step(action)

            # 학습용 보상 shaping:
            # - '넘어짐(done)'에는 패널티를 주어 조기 실패를 강하게 학습
            # - '시간제한(truncated=500)'은 성공이므로 패널티를 주지 않음
            train_reward = -10.0 if (done and not truncated) else float(reward)

            # 리플레이 버퍼에 저장 + 한 스텝 학습
            agent.store_transition(state, action, train_reward, next_state, done or truncated)
            agent.update()

            # 다음 스텝 준비
            state = next_state
            total_reward += float(reward)  # 그래프/로그는 원보상 합산(=환경이 주는 1점)

            if done or truncated:
                break

        # 타깃 네트워크 동기화(느리게 갱신하여 학습 안정화)
        if episode % TARGET_UPDATE_INTERVAL == 0:
            agent.update_target()

        # 로그 출력용 이동평균(최근 100 에피소드)
        episode_rewards.append(total_reward)
        avg100 = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
        print(f"Episode {episode:4d} - Reward: {total_reward:6.1f} - Avg(100): {avg100:6.2f}")

        # ----------------------------
        # 500 달성 시: 캡처/평가/체크포인트
        # ----------------------------
        if total_reward >= 500.0: # 500점 달성 시
            if first_500_ep is None:    # 처음 500 달성 시점 기록
                first_500_ep = episode  # 그래프에서 수직선으로 표시
            # 원본 훈련 모델 저장 (증빙용)
            torch.save(agent.policy_net.state_dict(), f"dqn_cartpole_500_train_ep{episode}.pth")    
            with open("500_hits.txt", "a", encoding="utf-8") as f:
                f.write(f"ep={episode}, avg100={avg100:.2f}\n")
            print("TRAIN에서 500 달성! 모델 저장 완료")

            # 즉시 평가(ε=0)로 안정성 체크
            scores = evaluate_greedy(env, agent, n=EVAL_TRIALS)
            avg_eval = float(np.mean(scores))
            std_eval = float(np.std(scores))
            sr = sum(1 for s in scores if s >= 500.0) / EVAL_TRIALS  # 500 성공 비율
            eval_points.append((episode, avg_eval))
            eval_history.append((episode, avg_eval, sr, std_eval))
            print(f"[EVAL x{EVAL_TRIALS}] avg={avg_eval:.1f}, std={std_eval:.1f}, success_rate={sr:.2f}")

            # 최고 모델 저장 (평가 평균 기준)
            if avg_eval > best_eval: # 평가 평균 갱신
                best_eval = avg_eval 
                torch.save(agent.policy_net.state_dict(), "dqn_cartpole_best_eval.pth")

            # 평가 히스토리 CSV로 저장(중간중간 확인/보고서 첨부용)
            try:
                with open("eval_history.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["episode", "eval_avg", "success_rate", "std"])
                    w.writerows(eval_history)
            except Exception:
                pass

            # 안정성 기준 충족 여부 갱신
            if (avg_eval >= STOP_MEAN) and (sr >= STOP_SUCCESS_RATE) and (std_eval <= STOP_STD):   # 평균/성공률/표준편차 기준  
                stable_hits += 1
            else:
                stable_hits = 0

            # 연속 만족 시 조기중단
            if stable_hits >= STABLE_EVALS:     # 연속 안정성 기준 만족 횟수
                # 성공 모델 저장
                torch.save(agent.policy_net.state_dict(), "dqn_cartpole_success.pth")
                print("조기중단: 평가가 충분히 안정적이어서 학습 종료합니다.")
                break

        # ----------------------------
        # 주기적 평가 (EVAL_EVERY 에피소드마다)
        # ----------------------------
        if (episode + 1) % EVAL_EVERY == 0:     # EVAL_EVERY 에피소드마다 평가
            scores = evaluate_greedy(env, agent, n=EVAL_TRIALS)
            avg_eval = float(np.mean(scores))
            std_eval = float(np.std(scores))
            sr = sum(1 for s in scores if s >= 500.0) / EVAL_TRIALS
            eval_points.append((episode, avg_eval))
            eval_history.append((episode, avg_eval, sr, std_eval))
            print(f"[PERIODIC EVAL ep{episode}] avg={avg_eval:.1f}, std={std_eval:.1f}, success_rate={sr:.2f}")

            # 최고 모델 갱신
            if avg_eval > best_eval:    # 평가 평균 갱신
                best_eval = avg_eval
                torch.save(agent.policy_net.state_dict(), "dqn_cartpole_best_eval.pth")

            # CSV 저장(누적)
            try:
                with open("eval_history.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["episode", "eval_avg", "success_rate", "std"])
                    w.writerows(eval_history)
            except Exception:
                pass

            # 안정성 기준 체크
            if (avg_eval >= STOP_MEAN) and (sr >= STOP_SUCCESS_RATE) and (std_eval <= STOP_STD):    # 평균/성공률/표준편차 기준
                stable_hits += 1
            else:
                stable_hits = 0

            if stable_hits >= STABLE_EVALS:   # 연속 안정성 기준 만족 횟수
                torch.save(agent.policy_net.state_dict(), "dqn_cartpole_success.pth")
                print("조기중단: 평가가 충분히 안정적이어서 학습 종료합니다.")    
                break

            # 플래토 감지 : 최근 평가 평균 변동이 거의 없으면 종료
            if len(eval_history) >= PLATEAU_PATIENCE:
                window = [e[1] for e in eval_history[-PLATEAU_PATIENCE:]]
                if max(window) - min(window) <= PLATEAU_DELTA:
                    print("조기중단: 성능이 플래토 구간으로 판단되어 종료합니다.")  # 시간 절약하기 위함임
                    break

        # 하드 캡(최대 에피소드 도달)
        if episode + 1 >= EPISODES:
            print("EPISODES 한도 도달로 종료합니다.")
            break

    env.close() # 환경 닫기

    # ----------------------------
    # 결과 그래프 그리기
    # ----------------------------
    plt.figure(figsize=(9, 6))
    # 에피소드 보상(원보상 합) - 노이즈가 크므로 얇게
    plt.plot(episode_rewards, label="Reward per Episode", alpha=0.35)

    # EMA(지수이동평균) - 빠르게 추세 확인
    ema, m, alpha = [], 0.0, 0.1
    for r in episode_rewards:
        m = alpha * r + (1 - alpha) * m
        ema.append(m)
    plt.plot(ema, label="EMA", linewidth=2)

    # MA100(최근 100 평균) - 안정화 지표
    if len(episode_rewards) >= 100:
        ma100 = [np.mean(episode_rewards[max(0, i-99): i+1]) for i in range(len(episode_rewards))]
        plt.plot(ma100, label="MA100", linewidth=2)

    # 수평선: CartPole 최대 보상 500
    plt.axhline(500, color="gray", linestyle="--", linewidth=1, label="Max Reward (500)")

    # 첫 500 달성 에피소드 수직선
    if first_500_ep is not None:
        plt.axvline(first_500_ep, color="tab:green", linestyle=":", linewidth=1.5, label="First 500 hit")

    # 주기적 평가 평균(ε=0) 점선
    if eval_points:
        xs, ys = zip(*eval_points)
        plt.plot(xs, ys, marker="x", linewidth=1.5, label="Eval avg (ε=0)")

    # 500 달성한 에피소드에 동그라미 마커
    hits = [i for i, r in enumerate(episode_rewards) if r >= 500.0]
    if hits:
        plt.scatter(hits, [episode_rewards[i] for i in hits],
                    s=30, marker="o", edgecolors="k", facecolors="none", label="500 Hit")
    # 표 제목 및 레이블 
    plt.ylim(0, 520)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN on CartPole (Early Stop: mean≥495, sr≥0.90, std≤8, ×3)") 
    plt.legend()
    plt.tight_layout()
    plt.savefig("dqn_result.png", dpi=150)
    plt.show()

    # 최종 가중치 백업(학습 종료 시점)
    torch.save(agent.policy_net.state_dict(), "dqn_cartpole_last.pth")

if __name__ == "__main__":
    main()
