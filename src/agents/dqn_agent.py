"""
DQN Agent

Deep Q-Network 에이전트 구현
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from src.config.logging_config import logger


class DQNAgent:
    """DQN 에이전트"""

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128,
        learning_rate=1e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        target_update_freq=1000,
        device=None,
        dueling=False,
    ):
        """
        Args:
            state_dim (int): 상태 차원
            action_dim (int): 행동 차원
            hidden_dim (int): 은닉층 차원
            learning_rate (float): 학습률
            gamma (float): 할인 계수
            epsilon_start (float): 초기 탐험 확률
            epsilon_end (float): 최종 탐험 확률
            epsilon_decay (float): 탐험 확률 감소율
            target_update_freq (int): Target Network 업데이트 빈도
            device (str): 디바이스 (cuda/cpu)
            dueling (bool): Dueling DQN 사용 여부
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq

        # 디바이스 설정
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 네트워크 생성
        from src.networks.dqn_network import create_dqn

        self.policy_net = create_dqn(state_dim, action_dim, hidden_dim, dueling).to(
            self.device
        )
        self.target_net = create_dqn(state_dim, action_dim, hidden_dim, dueling).to(
            self.device
        )

        # Target Network 초기화 (Policy Network 복사)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target Network는 평가 모드

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # Loss function
        self.criterion = nn.MSELoss()

        # 학습 상태
        self.steps = 0
        self.episodes = 0

        logger.info(
            "DQNAgent 초기화",
            state_dim=state_dim,
            action_dim=action_dim,
            device=str(self.device),
            dueling=dueling,
            learning_rate=learning_rate,
            gamma=gamma,
        )

    def select_action(self, state, training=True):
        """
        ε-greedy 행동 선택

        Args:
            state (np.ndarray): 현재 상태
            training (bool): 학습 모드 여부

        Returns:
            int: 선택된 행동
        """
        # 탐험 (ε 확률로 랜덤 행동)
        if training and np.random.random() < self.epsilon:
            action = np.random.randint(0, self.action_dim)
            return action

        # 활용 (최대 Q값 행동)
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            action = q_values.argmax(dim=1).item()

        return action

    def train_step(self, batch):
        """
        Q-Learning 업데이트 스텝

        Args:
            batch (tuple): (states, actions, rewards, next_states, dones)

        Returns:
            float: Loss 값
        """
        states, actions, rewards, next_states, dones = batch

        # NumPy → Tensor 변환
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 현재 Q값 예측: Q(s, a)
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # 다음 상태의 최대 Q값: max Q(s', a')
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1)[0]
            # 목표 Q값: r + γ * max Q(s', a') * (1 - done)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)

        # Loss 계산
        loss = self.criterion(current_q_values.squeeze(), target_q_values)

        # 역전파 및 최적화
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient Clipping (안정성)
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)

        self.optimizer.step()

        # 스텝 카운트
        self.steps += 1

        # Target Network 업데이트
        if self.steps % self.target_update_freq == 0:
            self.update_target_network()
            logger.debug("Target Network 업데이트", steps=self.steps)

        return loss.item()

    def update_target_network(self):
        """Target Network 업데이트 (Policy Network 복사)"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):
        """Epsilon 감소"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episodes += 1

        if self.episodes % 100 == 0:
            logger.info("Epsilon 업데이트", episode=self.episodes, epsilon=self.epsilon)

    def save(self, filepath):
        """
        모델 저장

        Args:
            filepath (str or Path): 저장 경로
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "policy_net_state_dict": self.policy_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps": self.steps,
            "episodes": self.episodes,
        }

        torch.save(checkpoint, filepath)
        logger.info("모델 저장", filepath=str(filepath), episodes=self.episodes)

    def load(self, filepath):
        """
        모델 로드

        Args:
            filepath (str or Path): 로드 경로
        """
        filepath = Path(filepath)

        if not filepath.exists():
            logger.error("모델 파일을 찾을 수 없습니다", filepath=str(filepath))
            raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {filepath}")

        checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)

        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]
        self.steps = checkpoint["steps"]
        self.episodes = checkpoint["episodes"]

        logger.info(
            "모델 로드",
            filepath=str(filepath),
            episodes=self.episodes,
            steps=self.steps,
            epsilon=self.epsilon,
        )

    def get_q_values(self, state):
        """
        상태의 Q-values 반환 (디버깅용)

        Args:
            state (np.ndarray): 상태

        Returns:
            np.ndarray: Q-values
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.cpu().numpy()[0]


if __name__ == "__main__":
    # 테스트
    print("=== DQNAgent 테스트 ===")

    state_dim = 6
    action_dim = 3

    agent = DQNAgent(state_dim, action_dim)

    print(f"Policy Network:\n{agent.policy_net}\n")
    print(f"Device: {agent.device}")
    print(f"Epsilon: {agent.epsilon}")

    # 행동 선택 테스트
    dummy_state = np.random.rand(state_dim)
    action = agent.select_action(dummy_state)
    print(f"\n선택된 행동: {action}")

    q_values = agent.get_q_values(dummy_state)
    print(f"Q-values: {q_values}")

    # 학습 스텝 테스트
    batch_size = 32
    states = np.random.rand(batch_size, state_dim)
    actions = np.random.randint(0, action_dim, size=batch_size)
    rewards = np.random.rand(batch_size)
    next_states = np.random.rand(batch_size, state_dim)
    dones = np.random.rand(batch_size) > 0.9

    batch = (states, actions, rewards, next_states, dones)
    loss = agent.train_step(batch)
    print(f"\nTraining loss: {loss:.4f}")

    # Epsilon 감소
    agent.decay_epsilon()
    print(f"Epsilon after decay: {agent.epsilon:.4f}")

    print("\n✅ DQNAgent 테스트 완료")
