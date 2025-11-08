"""
Experience Replay Buffer

강화학습 경험 저장 및 샘플링
"""

import numpy as np
import random
from collections import deque
from src.config.logging_config import logger


class ReplayBuffer:
    """Experience Replay Buffer

    (state, action, reward, next_state, done) transition을 저장하고
    랜덤 샘플링을 제공
    """

    def __init__(self, capacity=100000):
        """
        Args:
            capacity (int): 버퍼 최대 크기
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity

        logger.info("ReplayBuffer 초기화", capacity=capacity)

    def push(self, state, action, reward, next_state, done):
        """
        Transition 저장

        Args:
            state (np.ndarray): 현재 상태
            action (int): 행동
            reward (float): 보상
            next_state (np.ndarray): 다음 상태
            done (bool): 종료 여부
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        랜덤 배치 샘플링

        Args:
            batch_size (int): 샘플링할 배치 크기

        Returns:
            tuple: (states, actions, rewards, next_states, dones)
                - states: np.ndarray [batch_size, state_dim]
                - actions: np.ndarray [batch_size]
                - rewards: np.ndarray [batch_size]
                - next_states: np.ndarray [batch_size, state_dim]
                - dones: np.ndarray [batch_size]
        """
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"버퍼에 충분한 데이터가 없습니다: {len(self.buffer)} < {batch_size}"
            )

        # 랜덤 샘플링
        batch = random.sample(self.buffer, batch_size)

        # 배치를 개별 컴포넌트로 분리
        states = np.array([transition[0] for transition in batch])
        actions = np.array([transition[1] for transition in batch])
        rewards = np.array([transition[2] for transition in batch])
        next_states = np.array([transition[3] for transition in batch])
        dones = np.array([transition[4] for transition in batch])

        return states, actions, rewards, next_states, dones

    def __len__(self):
        """버퍼 현재 크기"""
        return len(self.buffer)

    def is_ready(self, min_size):
        """
        학습 시작 가능 여부 확인

        Args:
            min_size (int): 최소 필요 크기

        Returns:
            bool: 학습 가능 여부
        """
        return len(self.buffer) >= min_size


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay Buffer

    중요한 transition에 더 높은 확률로 샘플링
    (고급 기능 - 선택적 사용)
    """

    def __init__(self, capacity=100000, alpha=0.6):
        """
        Args:
            capacity (int): 버퍼 최대 크기
            alpha (float): 우선순위 지수 (0: 균등, 1: 완전 우선순위)
        """
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

        logger.info("PrioritizedReplayBuffer 초기화", capacity=capacity, alpha=alpha)

    def push(self, state, action, reward, next_state, done):
        """Transition 저장"""
        max_priority = self.priorities.max() if self.size > 0 else 1.0

        if self.size < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)

        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, beta=0.4):
        """
        우선순위 기반 샘플링

        Args:
            batch_size (int): 배치 크기
            beta (float): importance sampling 가중치 (0: 보정 없음, 1: 완전 보정)

        Returns:
            tuple: (states, actions, rewards, next_states, dones, indices, weights)
        """
        if self.size < batch_size:
            raise ValueError(f"버퍼에 충분한 데이터가 없습니다: {self.size} < {batch_size}")

        # 우선순위 기반 샘플링 확률 계산
        priorities = self.priorities[: self.size]
        probabilities = priorities**self.alpha
        probabilities /= probabilities.sum()

        # 샘플링
        indices = np.random.choice(self.size, batch_size, p=probabilities)
        batch = [self.buffer[idx] for idx in indices]

        # Importance sampling 가중치 계산
        weights = (self.size * probabilities[indices]) ** (-beta)
        weights /= weights.max()

        # 배치 분리
        states = np.array([transition[0] for transition in batch])
        actions = np.array([transition[1] for transition in batch])
        rewards = np.array([transition[2] for transition in batch])
        next_states = np.array([transition[3] for transition in batch])
        dones = np.array([transition[4] for transition in batch])

        return states, actions, rewards, next_states, dones, indices, weights

    def update_priorities(self, indices, priorities):
        """
        우선순위 업데이트

        Args:
            indices (np.ndarray): 업데이트할 인덱스
            priorities (np.ndarray): 새로운 우선순위 값
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority

    def __len__(self):
        return self.size

    def is_ready(self, min_size):
        return self.size >= min_size


if __name__ == "__main__":
    # 테스트
    print("=== ReplayBuffer 테스트 ===")
    buffer = ReplayBuffer(capacity=1000)

    # 데이터 추가
    for i in range(100):
        state = np.random.rand(6)
        action = np.random.randint(0, 3)
        reward = np.random.rand()
        next_state = np.random.rand(6)
        done = np.random.rand() > 0.9

        buffer.push(state, action, reward, next_state, done)

    print(f"버퍼 크기: {len(buffer)}")

    # 샘플링
    batch_size = 32
    states, actions, rewards, next_states, dones = buffer.sample(batch_size)

    print(f"States shape: {states.shape}")
    print(f"Actions shape: {actions.shape}")
    print(f"Rewards shape: {rewards.shape}")
    print(f"Next states shape: {next_states.shape}")
    print(f"Dones shape: {dones.shape}")
    print(f"학습 준비: {buffer.is_ready(50)}")

    print("\n=== PrioritizedReplayBuffer 테스트 ===")
    pri_buffer = PrioritizedReplayBuffer(capacity=1000, alpha=0.6)

    # 데이터 추가
    for i in range(100):
        state = np.random.rand(6)
        action = np.random.randint(0, 3)
        reward = np.random.rand()
        next_state = np.random.rand(6)
        done = np.random.rand() > 0.9

        pri_buffer.push(state, action, reward, next_state, done)

    print(f"버퍼 크기: {len(pri_buffer)}")

    # 샘플링
    states, actions, rewards, next_states, dones, indices, weights = pri_buffer.sample(
        batch_size, beta=0.4
    )

    print(f"States shape: {states.shape}")
    print(f"Weights shape: {weights.shape}")
    print(f"Weights 샘플: {weights[:5]}")
