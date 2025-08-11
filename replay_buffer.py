import random
from collections import deque
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity):
        """
        경험(transition)을 저장하는 버퍼 초기화
        capacity : 버퍼에 저장 가능한 최대 transition 개수

        - deque(maxlen=capacity)를 사용하면 capacity를 초과할 경우
          가장 오래된 데이터가 자동으로 삭제됨 = FIFO구조
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """
        하나의 transition(상태-행동-보상-다음상태-종료여부)을 버퍼에 저장
        state       : 현재 상태 (state vector)
        action      : 수행한 행동 (정수 인덱스)
        reward      : 행동에 따른 보상 (float)
        next_state  : 행동 후 도달한 다음 상태 (state vector)
        done        : 에피소드 종료 여부 (True/False)

        버퍼에는 (state, action, reward, next_state, done) 튜플 형태로 저장
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        버퍼에서 무작위로 batch_size만큼 샘플링
        - DQN 학습 시, 과거 경험을 랜덤하게 추출하여 데이터 상관성을 줄이고
          더 안정적인 학습을 가능하게 함 (Experience Replay)
        
        반환값:
          states      : np.array, shape=(batch_size, state_dim)
          actions     : np.array, shape=(batch_size,)
          rewards     : np.array, shape=(batch_size,)
          next_states : np.array, shape=(batch_size, state_dim)
          dones       : np.array, shape=(batch_size,)  (1.0 if done else 0.0)
        """
        # 무작위로 batch_size 개수만큼 transition 샘플 선택
        samples = random.sample(self.buffer, batch_size)

        # zip(*)으로 각 요소별로 묶음
        states, actions, rewards, next_states, dones = zip(*samples)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),  # float32로 변환
            np.array(next_states),
            np.array(dones, dtype=np.float32)     # True/False → 1.0/0.0
        )

    def __len__(self):
        """
        현재 버퍼에 저장된 transition 개수 반환
        len(replay_buffer) 로 사용 가능
        """
        return len(self.buffer)
