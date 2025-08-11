import random
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
from dqn_model import DQN

class DQNAgent:
    def __init__(self, state_dim, action_dim, device, batch_size=128):
        """
        DQN 에이전트
        - policy_net : 현재 정책(행동가치 함수 Q(s, a; θ))을 근사하는 신경망
        - target_net : 타깃 Q(s, a; θ^-)을 근사하는 신경망 (느리게 동기화하여 안정화)
        - replay memory : 과거 transition을 모아 미니배치로 학습(상관성 ↓, 분포 안정화)
        """
        self.device = device
        self.batch_size = batch_size

        # Q-network 두 개 구성: 학습은 policy_net에만, target_net은 고정/주기적 동기화
        self.policy_net = DQN(state_dim, action_dim).to(device)
        self.target_net = DQN(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())  # 가중치 동기화(초기)
        self.target_net.eval()  # 타깃 네트워크는 추론 모드로 사용

        # 옵티마이저 (Adam): 학습률은 CartPole에 보편적으로 무난한 5e-4 사용
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=5e-4)

        # 경험 리플레이 버퍼(고정 길이 큐): (s, a, r, s', done) 저장
        self.memory = deque(maxlen=50000)

        # 강화학습 하이퍼파라미터
        self.gamma = 0.99                # 할인율 γ
        self.epsilon = 0.9               # ε-greedy 초기 탐색 비율
        self.epsilon_min = 0.05          # ε 하한
        self.epsilon_decay = 0.999       # 매 스텝(업데이트 호출 시점)마다 ε ← ε * decay

        self.action_dim = action_dim

    def select_action(self, state):
        """
        ε-greedy 정책으로 행동 선택
        - 확률 ε로 랜덤 행동(탐색)
        - 확률 (1-ε)로 Q값이 최대인 행동(활용)
        state : shape = (state_dim,)
        return: int (0 ~ action_dim-1)
        """
        if random.random() < self.epsilon: # ε 확률로 랜덤 행동 선택
            return random.randint(0, self.action_dim - 1)

        # 신경망 입력 텐서로 변환 (배치 차원 추가)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():                      # 행동 선택 시에는 그래디언트 불필요
            q_values = self.policy_net(state_tensor)  # shape = (1, action_dim)
        return q_values.argmax().item()            # 최대 Q의 인덱스(행동) 반환

    def store_transition(self, state, action, reward, next_state, done):
        """
        리플레이 버퍼에 transition 저장
        done: 에피소드 종료 여부 (bool)
        """
        self.memory.append((state, action, reward, next_state, done))

    def update(self):
        """
        Q-network 업데이트
        - 리플레이 버퍼에서 미니배치 샘플 → TD 타깃 계산 → MSE 손실 최소화
        - 타깃 Q는 target_net으로 계산하여 안정화(지연된 타깃)
        """
        if len(self.memory) < self.batch_size:
            return  # 학습을 시작할 만큼 데이터가 아직 충분하지 않음

        # 미니배치 샘플링
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # 텐서 변환
        # states: (B, state_dim), actions: (B, 1), rewards: (B, 1), next_states: (B, state_dim), dones: (B, 1)
        states = torch.FloatTensor(states).to(self.device)  
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Q(s, a; θ) 현재 네트워크의 Q값에서 선택한 행동 a의 Q만 추출
        # policy_net(states): (B, action_dim)
        # gather(1, actions): (B, 1)  ← 각 샘플의 실제로 취한 action의 Q
        q_values = self.policy_net(states).gather(1, actions)

        # 타깃 Q 계산: r + γ * max_a' Q_target(s', a') * (1 - done)
        # done이면 다음 상태가 없으므로 부트스트랩 항 제거
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)  # (B, 1)
            target_q = rewards + (1 - dones) * self.gamma * next_q_values        # (B, 1)

        # 손실: MSE(Q_current, Q_target)
        loss = F.mse_loss(q_values, target_q)

        # 역전파 및 한 스텝 최적화
        self.optimizer.zero_grad()
        loss.backward()
        # 선택) 기울기 폭주 방지: torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        # ε 감소 (탐색 → 활용으로 서서히 전환)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            # 수치 안정: 너무 작아지지 않도록 하한 클램프
            if self.epsilon < self.epsilon_min:
                self.epsilon = self.epsilon_min

    def update_target(self):
        """
        타깃 네트워크 θ^- ← θ 동기화
        - 보통 학습 루프에서 일정 간격으로 호출하여 훈련 안정화
        """
        self.target_net.load_state_dict(self.policy_net.state_dict())
