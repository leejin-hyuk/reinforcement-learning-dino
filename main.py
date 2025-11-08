"""
DQN 학습 메인 스크립트

Chrome Dino Game 강화학습 에이전트 학습
"""

import os
import argparse
from pathlib import Path
import numpy as np
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter

from src.envs.dino_env import DinoGameEnv
from src.agents.dqn_agent import DQNAgent
from src.utils.replay_buffer import ReplayBuffer
from src.config.logging_config import logger


class Trainer:
    """DQN 학습 트레이너"""

    def __init__(self, args):
        """
        Args:
            args: 커맨드 라인 인자
        """
        self.args = args

        # 디렉토리 생성
        self.checkpoint_dir = Path("checkpoints")
        self.log_dir = Path("logs")
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)

        # TensorBoard Writer
        run_name = f"dino_dqn_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.writer = SummaryWriter(log_dir=self.log_dir / run_name)

        # 환경 생성
        self.env = DinoGameEnv()

        # 에이전트 생성
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n

        self.agent = DQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            learning_rate=args.lr,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay,
            target_update_freq=args.target_update_freq,
            dueling=args.dueling,
        )

        # Replay Buffer
        self.replay_buffer = ReplayBuffer(capacity=args.buffer_size)

        # 학습 통계
        self.episode_rewards = []
        self.episode_lengths = []
        self.best_score = -float("inf")

        logger.info(
            "Trainer 초기화 완료",
            state_dim=state_dim,
            action_dim=action_dim,
            num_episodes=args.num_episodes,
            device=str(self.agent.device),
        )

    def train(self):
        """학습 루프"""
        logger.info("학습 시작", num_episodes=self.args.num_episodes)

        for episode in range(self.args.num_episodes):
            episode_reward, episode_length = self.run_episode(episode)

            # 통계 기록
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)

            # Epsilon 감소
            self.agent.decay_epsilon()

            # 로깅
            self.log_episode(episode, episode_reward, episode_length)

            # 체크포인트 저장
            if (episode + 1) % self.args.save_freq == 0:
                self.save_checkpoint(episode)

            # 최고 성능 모델 저장
            if episode_reward > self.best_score:
                self.best_score = episode_reward
                self.save_checkpoint(episode, best=True)

        logger.info("학습 완료", best_score=self.best_score)
        self.writer.close()

    def run_episode(self, episode):
        """
        한 에피소드 실행

        Args:
            episode (int): 에피소드 번호

        Returns:
            tuple: (총 보상, 에피소드 길이)
        """
        state, info = self.env.reset()
        episode_reward = 0
        episode_length = 0
        episode_losses = []

        while True:
            # 행동 선택
            action = self.agent.select_action(state, training=True)

            # 환경 스텝
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Replay Buffer에 저장
            self.replay_buffer.push(state, action, reward, next_state, done)

            # 학습 (버퍼에 충분한 데이터가 있을 때)
            min_size = max(self.args.min_buffer_size, self.args.batch_size)
            if self.replay_buffer.is_ready(min_size):
                if episode_length % self.args.train_freq == 0:
                    batch = self.replay_buffer.sample(self.args.batch_size)
                    loss = self.agent.train_step(batch)
                    episode_losses.append(loss)

            state = next_state
            episode_reward += reward
            episode_length += 1

            if done:
                break

        # 에피소드 평균 Loss
        avg_loss = np.mean(episode_losses) if episode_losses else 0.0

        return episode_reward, episode_length

    def log_episode(self, episode, episode_reward, episode_length):
        """에피소드 로깅"""
        # TensorBoard 로깅
        self.writer.add_scalar("Episode/Reward", episode_reward, episode)
        self.writer.add_scalar("Episode/Length", episode_length, episode)
        self.writer.add_scalar("Episode/Epsilon", self.agent.epsilon, episode)

        # 평균 통계 (최근 100 에피소드)
        if len(self.episode_rewards) >= 100:
            avg_reward = np.mean(self.episode_rewards[-100:])
            avg_length = np.mean(self.episode_lengths[-100:])
            self.writer.add_scalar("Episode/Avg_Reward_100", avg_reward, episode)
            self.writer.add_scalar("Episode/Avg_Length_100", avg_length, episode)

        # 콘솔 로깅
        if (episode + 1) % self.args.log_freq == 0:
            avg_reward = np.mean(self.episode_rewards[-self.args.log_freq :])
            avg_length = np.mean(self.episode_lengths[-self.args.log_freq :])

            logger.info(
                f"Episode {episode + 1}/{self.args.num_episodes}",
                avg_reward=f"{avg_reward:.2f}",
                avg_length=f"{avg_length:.1f}",
                epsilon=f"{self.agent.epsilon:.3f}",
                best_score=f"{self.best_score:.2f}",
            )

    def save_checkpoint(self, episode, best=False):
        """체크포인트 저장"""
        if best:
            filepath = self.checkpoint_dir / "best_model.pth"
        else:
            filepath = self.checkpoint_dir / f"dqn_ep{episode + 1}.pth"

        self.agent.save(filepath)

    def evaluate(self, num_episodes=10):
        """
        에이전트 평가

        Args:
            num_episodes (int): 평가 에피소드 수
        """
        logger.info("평가 시작", num_episodes=num_episodes)

        eval_rewards = []
        eval_lengths = []

        for episode in range(num_episodes):
            state, info = self.env.reset()
            episode_reward = 0
            episode_length = 0

            while True:
                # 탐험 없이 행동 선택
                action = self.agent.select_action(state, training=False)

                # 환경 스텝
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                state = next_state
                episode_reward += reward
                episode_length += 1

                if done:
                    break

            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)

            logger.info(
                f"Eval Episode {episode + 1}",
                reward=episode_reward,
                length=episode_length,
                score=info["score"],
            )

        avg_reward = np.mean(eval_rewards)
        avg_length = np.mean(eval_lengths)

        logger.info(
            "평가 완료",
            avg_reward=f"{avg_reward:.2f}",
            avg_length=f"{avg_length:.1f}",
        )


def parse_args():
    """커맨드 라인 인자 파싱"""
    parser = argparse.ArgumentParser(description="DQN 학습")

    # 학습 설정
    parser.add_argument("--num_episodes", type=int, default=2000, help="총 에피소드 수")
    parser.add_argument("--batch_size", type=int, default=32, help="배치 크기")
    parser.add_argument("--buffer_size", type=int, default=100000, help="Replay Buffer 크기")
    parser.add_argument(
        "--min_buffer_size", type=int, default=1000, help="학습 시작 최소 버퍼 크기"
    )
    parser.add_argument("--train_freq", type=int, default=4, help="학습 빈도 (스텝)")

    # 네트워크 설정
    parser.add_argument("--hidden_dim", type=int, default=128, help="은닉층 차원")
    parser.add_argument("--dueling", action="store_true", help="Dueling DQN 사용")

    # 하이퍼파라미터
    parser.add_argument("--lr", type=float, default=1e-4, help="학습률")
    parser.add_argument("--gamma", type=float, default=0.99, help="할인 계수")
    parser.add_argument("--epsilon_start", type=float, default=1.0, help="초기 Epsilon")
    parser.add_argument("--epsilon_end", type=float, default=0.01, help="최종 Epsilon")
    parser.add_argument("--epsilon_decay", type=float, default=0.995, help="Epsilon 감소율")
    parser.add_argument(
        "--target_update_freq", type=int, default=1000, help="Target Network 업데이트 빈도"
    )

    # 로깅 및 저장
    parser.add_argument("--log_freq", type=int, default=10, help="로깅 빈도 (에피소드)")
    parser.add_argument("--save_freq", type=int, default=100, help="체크포인트 저장 빈도")

    # 평가
    parser.add_argument("--eval", action="store_true", help="평가 모드")
    parser.add_argument("--load_model", type=str, default=None, help="로드할 모델 경로")
    parser.add_argument("--eval_episodes", type=int, default=10, help="평가 에피소드 수")

    return parser.parse_args()


def main():
    """메인 함수"""
    args = parse_args()

    # 로거 설정
    logger.info("=== DQN 학습 시작 ===")
    logger.info(f"Arguments: {vars(args)}")

    # Trainer 생성
    trainer = Trainer(args)

    # 평가 모드
    if args.eval:
        if args.load_model is None:
            logger.error("평가 모드에서는 --load_model이 필요합니다")
            return

        trainer.agent.load(args.load_model)
        trainer.evaluate(num_episodes=args.eval_episodes)

    # 학습 모드
    else:
        # 모델 로드 (재개)
        if args.load_model is not None:
            trainer.agent.load(args.load_model)

        # 학습 시작
        trainer.train()


if __name__ == "__main__":
    main()
