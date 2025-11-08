"""
Chrome Dino Game Environment

Gymnasium 인터페이스를 따르는 Chrome Dino Game 환경
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.config.logging_config import logger


class DinoGameEnv(gym.Env):
    """Chrome Dino Game 환경 (Gymnasium 인터페이스)"""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode=None):
        super().__init__()

        self.render_mode = render_mode

        # 행동 공간: 0=아무것도 안함, 1=점프, 2=숙이기
        self.action_space = spaces.Discrete(3)

        # 상태 공간: [거리, 장애물높이, 장애물폭, 게임속도, 공룡y좌표, 다음장애물거리]
        # 모두 0-1로 정규화
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(6,), dtype=np.float32
        )

        # 게임 상수
        self.GROUND_Y = 0  # 지면 y 좌표
        self.JUMP_HEIGHT = 100  # 점프 최대 높이
        self.DUCK_HEIGHT = 50  # 숙이기 높이
        self.INITIAL_SPEED = 5  # 초기 게임 속도
        self.MAX_SPEED = 15  # 최대 게임 속도
        self.MAX_DISTANCE = 1000  # 최대 감지 거리
        self.OBSTACLE_MIN_HEIGHT = 30  # 장애물 최소 높이
        self.OBSTACLE_MAX_HEIGHT = 80  # 장애물 최대 높이

        # 게임 상태
        self.dino_y = self.GROUND_Y  # 공룡 y 좌표
        self.dino_velocity = 0  # 공룡 수직 속도
        self.game_speed = self.INITIAL_SPEED
        self.score = 0
        self.obstacles = []  # (x, height, width) 리스트
        self.is_jumping = False
        self.is_ducking = False

        # 에피소드 정보
        self.steps = 0
        self.max_steps = 10000

        logger.info("DinoGameEnv 초기화 완료")

    def reset(self, seed=None, options=None):
        """환경 초기화"""
        super().reset(seed=seed)

        self.dino_y = self.GROUND_Y
        self.dino_velocity = 0
        self.game_speed = self.INITIAL_SPEED
        self.score = 0
        self.obstacles = []
        self.is_jumping = False
        self.is_ducking = False
        self.steps = 0

        # 초기 장애물 생성
        self._spawn_obstacle()

        observation = self._get_observation()
        info = self._get_info()

        logger.debug("환경 리셋 완료", observation=observation.tolist())

        return observation, info

    def step(self, action):
        """한 스텝 진행"""
        self.steps += 1

        # 행동 실행
        self._execute_action(action)

        # 물리 시뮬레이션
        self._update_physics()

        # 장애물 업데이트
        self._update_obstacles()

        # 충돌 검사
        collision = self._check_collision()

        # 보상 계산
        reward = self._calculate_reward(action, collision)

        # 관측값
        observation = self._get_observation()

        # 종료 조건
        terminated = collision
        truncated = self.steps >= self.max_steps

        info = self._get_info()

        if terminated:
            logger.info(
                "에피소드 종료 (충돌)",
                score=self.score,
                steps=self.steps,
                reason="collision",
            )
        elif truncated:
            logger.info(
                "에피소드 종료 (최대 스텝)",
                score=self.score,
                steps=self.steps,
                reason="max_steps",
            )

        return observation, reward, terminated, truncated, info

    def _execute_action(self, action):
        """행동 실행"""
        if action == 1:  # 점프
            if self.dino_y == self.GROUND_Y and not self.is_jumping:
                self.dino_velocity = 20  # 점프 초기 속도
                self.is_jumping = True
                self.is_ducking = False
                logger.debug("점프 실행", dino_y=self.dino_y)

        elif action == 2:  # 숙이기
            if not self.is_jumping:
                self.is_ducking = True
                logger.debug("숙이기 실행")

        else:  # 아무것도 안함
            if self.dino_y == self.GROUND_Y:
                self.is_ducking = False

    def _update_physics(self):
        """물리 시뮬레이션 (중력, 점프)"""
        # 중력 적용
        if self.is_jumping:
            self.dino_y += self.dino_velocity
            self.dino_velocity -= 2  # 중력

            # 착지
            if self.dino_y <= self.GROUND_Y:
                self.dino_y = self.GROUND_Y
                self.dino_velocity = 0
                self.is_jumping = False

        # 게임 속도 증가 (난이도 상승)
        if self.steps % 100 == 0 and self.game_speed < self.MAX_SPEED:
            self.game_speed += 0.5

    def _update_obstacles(self):
        """장애물 위치 업데이트 및 새 장애물 생성"""
        # 기존 장애물 이동
        for i in range(len(self.obstacles)):
            x, height, width = self.obstacles[i]
            x -= self.game_speed
            self.obstacles[i] = (x, height, width)

        # 화면 밖으로 나간 장애물 제거 및 점수 증가
        obstacles_to_remove = [obs for obs in self.obstacles if obs[0] < -50]
        if obstacles_to_remove:
            self.score += len(obstacles_to_remove)
            logger.debug("장애물 통과", score=self.score)

        self.obstacles = [obs for obs in self.obstacles if obs[0] >= -50]

        # 새 장애물 생성
        if not self.obstacles or self.obstacles[-1][0] < 700:
            if np.random.random() < 0.02:  # 2% 확률로 생성
                self._spawn_obstacle()

    def _spawn_obstacle(self):
        """새 장애물 생성"""
        x = self.MAX_DISTANCE if self.obstacles else 500
        height = np.random.randint(self.OBSTACLE_MIN_HEIGHT, self.OBSTACLE_MAX_HEIGHT)
        width = np.random.randint(20, 50)

        self.obstacles.append((x, height, width))
        logger.debug("장애물 생성", x=x, height=height, width=width)

    def _check_collision(self):
        """충돌 검사"""
        dino_x = 50  # 공룡의 x 좌표 (고정)
        dino_width = 40
        dino_height = 60 if not self.is_ducking else 30

        for x, obs_height, obs_width in self.obstacles:
            # 장애물이 공룡 범위 안에 있는지
            if x < dino_x + dino_width and x + obs_width > dino_x:
                # 높이 충돌 검사
                if self.dino_y < obs_height:
                    logger.warning(
                        "충돌 감지",
                        dino_y=self.dino_y,
                        obs_x=x,
                        obs_height=obs_height,
                    )
                    return True

        return False

    def _calculate_reward(self, action, collision):
        """보상 함수 (Reward Shaping)"""
        reward = 0.0

        # 1. 충돌 패널티
        if collision:
            return -10.0

        # 2. 생존 보상
        reward += 0.1

        # 3. 장애물 통과 보너스 (점수 기반)
        if self.score > 0 and self.steps % 10 == 0:
            reward += 5.0

        # 4. 거리 기반 위험도 패널티/보너스
        if self.obstacles:
            closest_obs = min(self.obstacles, key=lambda obs: obs[0])
            distance = closest_obs[0]

            # 위험한데 아무것도 안함
            if distance < 100 and action == 0:
                reward -= 0.5

            # 불필요한 점프
            if action == 1 and distance > 300:
                reward -= 0.1

            # 적절한 타이밍 보너스
            if action in [1, 2] and 80 < distance < 150:
                reward += 0.5

        return reward

    def _get_observation(self):
        """현재 관측값 반환 (정규화된 상태)"""
        # 가장 가까운 장애물 찾기
        if self.obstacles:
            closest_obs = min(self.obstacles, key=lambda obs: obs[0])
            distance = closest_obs[0]
            obs_height = closest_obs[1]
            obs_width = closest_obs[2]
        else:
            distance = self.MAX_DISTANCE
            obs_height = 0
            obs_width = 0

        # 두 번째 장애물 거리
        if len(self.obstacles) > 1:
            second_closest = sorted(self.obstacles, key=lambda obs: obs[0])[1]
            next_distance = second_closest[0]
        else:
            next_distance = self.MAX_DISTANCE

        # 정규화 (0-1 범위)
        observation = np.array(
            [
                distance / self.MAX_DISTANCE,  # 장애물까지 거리
                obs_height / self.OBSTACLE_MAX_HEIGHT,  # 장애물 높이
                obs_width / 50,  # 장애물 폭
                self.game_speed / self.MAX_SPEED,  # 게임 속도
                self.dino_y / self.JUMP_HEIGHT,  # 공룡 y 좌표
                next_distance / self.MAX_DISTANCE,  # 다음 장애물 거리
            ],
            dtype=np.float32,
        )

        return observation

    def _get_info(self):
        """추가 정보 반환"""
        return {
            "score": self.score,
            "steps": self.steps,
            "game_speed": self.game_speed,
            "obstacles_count": len(self.obstacles),
            "is_jumping": self.is_jumping,
            "is_ducking": self.is_ducking,
        }

    def render(self):
        """렌더링 (옵션)"""
        if self.render_mode == "human":
            # 간단한 텍스트 출력
            print(f"Score: {self.score}, Speed: {self.game_speed:.1f}, Y: {self.dino_y}")

    def close(self):
        """환경 종료"""
        logger.info("DinoGameEnv 종료")
