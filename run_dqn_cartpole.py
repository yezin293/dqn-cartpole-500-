#샘플 코드: DQN 에이전트로 CartPole 환경에서 실행하기

import gymnasium as gym
from dqn_model import DQN

env = gym.make("CartPole-v1", render_mode="human")
state, _ = env.reset()

for _ in range(200):
    action = env.action_space.sample()
    next_state, reward, done, truncated, _ = env.step(action)
    if done or truncated:
        state, _ = env.reset()
    else:
        state = next_state

env.close()
