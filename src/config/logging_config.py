"""
Loguru 기반 로깅 설정 모듈

이 모듈은 프로젝트 전체에서 사용할 logger를 설정합니다.
다른 모듈에서는 다음과 같이 사용하세요:

    from config.logging_config import logger

    logger.info("정보 메시지")
    logger.error("에러 메시지")
    logger.debug("디버그 메시지")
"""

import os
import sys
from pathlib import Path
from loguru import logger

# 기본 logger 제거
logger.remove()

# 환경 설정
ENVIRONMENT = os.getenv("ENVIRONMENT", "dev").lower()
LOG_LEVEL = os.getenv("LOG_LEVEL", None)

# 환경별 기본 로그 레벨
ENV_LOG_LEVELS = {
    "dev": "DEBUG",
    "development": "DEBUG",
    "staging": "INFO",
    "prod": "WARNING",
    "production": "WARNING",
}

# 최종 로그 레벨 결정 (LOG_LEVEL이 있으면 우선)
FINAL_LOG_LEVEL = LOG_LEVEL or ENV_LOG_LEVELS.get(ENVIRONMENT, "DEBUG")

# 로그 디렉토리 생성
PROJECT_ROOT = Path(__file__).parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# 로그 포맷 (상세)
LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level> | "
    "{extra}"
)


# 1. 콘솔 핸들러 (INFO 이상, 컬러)
logger.add(
    sys.stderr,
    format=LOG_FORMAT,
    level="INFO",
    colorize=True,
    backtrace=True,
    diagnose=True,
)

# 2. app.log - 모든 로그 (INFO 이상)
logger.add(
    LOGS_DIR / "app.log",
    format=LOG_FORMAT,
    level="INFO",
    rotation="10 MB",  # 10MB마다 로테이션
    retention="30 days",  # 30일 보관
    compression="zip",  # 압축
    encoding="utf-8",
    backtrace=True,
    diagnose=True,
    serialize=False,  # 텍스트 포맷
)

# 3. error.log - ERROR 이상만
logger.add(
    LOGS_DIR / "error.log",
    format=LOG_FORMAT,
    level="ERROR",
    rotation="10 MB",
    retention="90 days",  # 에러는 90일 보관
    compression="zip",
    encoding="utf-8",
    backtrace=True,
    diagnose=True,
    serialize=True,  # JSON 포맷
)

# 4. debug.log - DEBUG 레벨 (개발 환경만)
if FINAL_LOG_LEVEL == "DEBUG":
    logger.add(
        LOGS_DIR / "debug.log",
        format=LOG_FORMAT,
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",  # 디버그는 7일만
        compression="zip",
        encoding="utf-8",
        backtrace=True,
        diagnose=True,
        serialize=False,
    )

# 로거 설정 완료 로그
logger.info(
    "Logging configured | Environment: {env} | Level: {level}",
    env=ENVIRONMENT,
    level=FINAL_LOG_LEVEL,
)

# 이 모듈을 import하면 설정된 logger를 사용할 수 있음
__all__ = ["logger"]
