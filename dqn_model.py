import torch.nn as nn

# DQN 모델 정의
# - DQN(Deep Q-Network)은 상태(state)를 입력받아 각 행동(action)에 대한 Q-value를 출력하는 신경망(노션 참고)
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        """
        state_dim : 환경의 상태(state) 차원 수
        action_dim : 가능한 행동(action)의 개수

        CartPole-v1 환경에서는
            state_dim = 4  (막대의 위치, 속도, 각도, 각속도)
            action_dim = 2 (왼쪽/오른쪽)
        """
        super(DQN, self).__init__()

        # 신경망 구조 정의
        # - 입력: state_dim 크기의 상태 벡터
        # - 은닉층 1: 128 뉴런, ReLU 활성화
        # - 은닉층 2: 128 뉴런, ReLU 활성화
        # - 출력층: action_dim 크기의 Q-value 벡터
        #   (각 행동에 대해 하나의 Q-value를 예측)
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),  # 첫 번째 완전연결층: state → 128차원
            nn.ReLU(),                  # 비선형 활성화 함수(ReLU)
            nn.Linear(128, 128),        # 두 번째 완전연결층: 128 → 128차원
            nn.ReLU(),                  # ReLU 활성화
            nn.Linear(128, action_dim)  # 출력층: 128 → action_dim (각 행동의 Q-value)
        )

    def forward(self, x):
        """
        순전파(forward) 함수
        x : 상태(state) 텐서, shape = (batch_size, state_dim)

        반환값:
            각 상태에 대한 모든 행동의 Q-value 벡터
            shape = (batch_size, action_dim)
        """
        return self.net(x)
