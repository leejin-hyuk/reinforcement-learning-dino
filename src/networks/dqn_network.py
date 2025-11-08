"""
DQN Network

Deep Q-Network 구조 정의
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config.logging_config import logger


class DQN(nn.Module):
    """Deep Q-Network (MLP)"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        """
        Args:
            state_dim (int): 상태 차원 (6)
            action_dim (int): 행동 차원 (3)
            hidden_dim (int): 은닉층 차원 (기본 128)
        """
        super(DQN, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # 네트워크 구조: 6 -> 128 -> 128 -> 3
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

        # 가중치 초기화
        self._initialize_weights()

        logger.info(
            "DQN 네트워크 초기화",
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            total_params=sum(p.numel() for p in self.parameters()),
        )

    def _initialize_weights(self):
        """가중치 초기화 (Xavier Initialization)"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, state):
        """
        순전파

        Args:
            state (torch.Tensor): 상태 [batch_size, state_dim]

        Returns:
            torch.Tensor: Q-values [batch_size, action_dim]
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)

        return q_values


class DuelingDQN(nn.Module):
    """Dueling DQN Architecture

    상태 가치 V(s)와 행동 우위 A(s,a)를 분리하여 학습
    Q(s,a) = V(s) + (A(s,a) - mean(A(s,·)))
    """

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        """
        Args:
            state_dim (int): 상태 차원
            action_dim (int): 행동 차원
            hidden_dim (int): 은닉층 차원
        """
        super(DuelingDQN, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # 공통 특징 추출층
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )

        # 상태 가치 V(s) 스트림
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )

        # 행동 우위 A(s,a) 스트림
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim)
        )

        # 가중치 초기화
        self._initialize_weights()

        logger.info(
            "DuelingDQN 네트워크 초기화",
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            total_params=sum(p.numel() for p in self.parameters()),
        )

    def _initialize_weights(self):
        """가중치 초기화"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, state):
        """
        순전파

        Args:
            state (torch.Tensor): 상태 [batch_size, state_dim]

        Returns:
            torch.Tensor: Q-values [batch_size, action_dim]
        """
        # 공통 특징 추출
        features = self.feature(state)

        # 상태 가치
        value = self.value_stream(features)

        # 행동 우위
        advantage = self.advantage_stream(features)

        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,·)))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values


def create_dqn(state_dim, action_dim, hidden_dim=128, dueling=False):
    """
    DQN 네트워크 생성 헬퍼 함수

    Args:
        state_dim (int): 상태 차원
        action_dim (int): 행동 차원
        hidden_dim (int): 은닉층 차원
        dueling (bool): Dueling DQN 사용 여부

    Returns:
        nn.Module: DQN 또는 DuelingDQN 네트워크
    """
    if dueling:
        network = DuelingDQN(state_dim, action_dim, hidden_dim)
        logger.info("DuelingDQN 네트워크 생성")
    else:
        network = DQN(state_dim, action_dim, hidden_dim)
        logger.info("DQN 네트워크 생성")

    return network


if __name__ == "__main__":
    # 테스트
    state_dim = 6
    action_dim = 3
    batch_size = 32

    # DQN 테스트
    print("=== DQN 테스트 ===")
    dqn = DQN(state_dim, action_dim)
    print(dqn)

    dummy_state = torch.randn(batch_size, state_dim)
    q_values = dqn(dummy_state)
    print(f"입력 shape: {dummy_state.shape}")
    print(f"출력 shape: {q_values.shape}")
    print(f"Q-values 샘플:\n{q_values[:3]}\n")

    # Dueling DQN 테스트
    print("=== Dueling DQN 테스트 ===")
    dueling_dqn = DuelingDQN(state_dim, action_dim)
    print(dueling_dqn)

    q_values = dueling_dqn(dummy_state)
    print(f"입력 shape: {dummy_state.shape}")
    print(f"출력 shape: {q_values.shape}")
    print(f"Q-values 샘플:\n{q_values[:3]}")
