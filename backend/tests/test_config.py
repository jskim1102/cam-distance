"""config.py 빈 env 안전 기본값 — 빈 문자열(set-but-empty)=미설정으로 폴백 (codex #3).

버그: 빈 문자열을 진짜값으로 취급해 MAX_IPCAMS="" → int("") → ValueError(import 크래시),
CORS_ORIGINS="" → main.py 에서 [""] (뜻 없는 출처 하나). 고침: 빈값=미설정.
CORS 기본값은 리버스 프록시(체크리스트 1번) 뒤로 같은 출처가 되면서 * 에서 빈 목록(다른 출처 허용 안 함)으로 바뀌었다.
config 는 import 시점에 env 를 읽으므로, env 를 세팅하고 importlib.reload 로 재평가해 검증한다.
"""

import importlib
import logging
from pathlib import Path

import pytest

from app.inference.models_dir import resolve_model_path


@pytest.fixture(autouse=True)
def _restore_config():
    """각 테스트 후 config 를 실제 env 로 재로드 — reload 로 오염된 모듈 전역을 원복(타 테스트 격리)."""
    yield
    import app.config
    importlib.reload(app.config)


def _reload_config(monkeypatch, **env):
    import app.config

    for key, val in env.items():
        monkeypatch.setenv(key, val)
    # load_dotenv(override=False) 라 monkeypatch 로 먼저 세팅한 env 가 .env 보다 우선한다.
    return importlib.reload(app.config)


def test_empty_max_ipcams_falls_back_to_16(monkeypatch):
    config = _reload_config(monkeypatch, MAX_IPCAMS="")
    assert config.MAX_IPCAMS == 16


def test_empty_cors_origins_means_no_cross_origin(monkeypatch):
    """화면과 API 가 같은 출처(프록시)라 기본으로 다른 출처를 열지 않는다 (R-13)."""
    config = _reload_config(monkeypatch, CORS_ORIGINS="")
    assert config.CORS_ORIGINS == ""
    assert config.cors_origin_list(config.CORS_ORIGINS) == []


def test_both_empty_imports_without_crash(monkeypatch):
    """둘 다 빈값이어도 import(=reload) 가 ValueError 없이 통과 + 안전기본 적용."""
    config = _reload_config(monkeypatch, MAX_IPCAMS="", CORS_ORIGINS="")
    assert config.MAX_IPCAMS == 16
    assert config.CORS_ORIGINS == ""


def test_set_values_are_respected(monkeypatch):
    """빈값이 아니면 실제 값을 쓴다(폴백이 정상값을 덮지 않는다)."""
    config = _reload_config(monkeypatch, MAX_IPCAMS="32", CORS_ORIGINS="http://example.com:5177")
    assert config.MAX_IPCAMS == 32
    assert config.CORS_ORIGINS == "http://example.com:5177"


@pytest.mark.parametrize(("raw", "expected"), [
    ("", []),  # codex #3: 빈 값이 [""] 가 되지 않는다
    ("*", ["*"]),
    ("http://a:1, ,http://b:2 ", ["http://a:1", "http://b:2"]),
])
def test_cors_origin_list_parses_comma_separated_origins(raw, expected):
    import app.config

    assert app.config.cors_origin_list(raw) == expected


def test_empty_yolo_model_uses_yolo26x_default(monkeypatch):
    config = _reload_config(monkeypatch, YOLO_DEFAULT_MODEL="")
    assert config.YOLO_DEFAULT_MODEL == "yolo26x.pt"


def test_unset_yolo_model_uses_yolo26x_default(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("YOLO_DEFAULT_MODEL", raising=False)
    assert _reload_config(monkeypatch).YOLO_DEFAULT_MODEL == "yolo26x.pt"


def test_invalid_yolo_default_model_falls_back_with_one_warning(monkeypatch, caplog):
    config = _reload_config(monkeypatch, YOLO_DEFAULT_MODEL="unknown.pt")
    assert config.YOLO_DEFAULT_MODEL == "yolo26x.pt"
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "unknown.pt" in warnings[0] and "yolo26x.pt" in warnings[0]


def test_explicit_yolo_model_override_is_respected(monkeypatch):
    config = _reload_config(monkeypatch, YOLO_DEFAULT_MODEL="yolo26s.pt")
    assert config.YOLO_DEFAULT_MODEL == "yolo26s.pt"


@pytest.mark.parametrize("directory", ["", "weights/detection"])
def test_weights_directory_is_relative_to_backend(monkeypatch, tmp_path, directory):
    monkeypatch.chdir(tmp_path)
    _reload_config(monkeypatch, YOLO_WEIGHTS_DIR=directory)
    name = "yolo26n.pt"
    expected = Path(__file__).resolve().parents[1] / (directory or "models") / name
    assert Path(resolve_model_path(name)) == expected


def test_absolute_weights_directory_is_used_as_configured(monkeypatch, tmp_path):
    _reload_config(monkeypatch, YOLO_WEIGHTS_DIR=str(tmp_path))
    name = "yolo26x.pt"
    assert Path(resolve_model_path(name)) == tmp_path / name


def test_streaming_core_logs_follow_app_logging(monkeypatch):
    """스트리밍 코어(capture · manager)는 rtsp-streaming.* 이름을 쓴다 — 앱 로거만 켜면 그 INFO 가 조용히 사라진다."""
    config = _reload_config(monkeypatch, LOG_LEVEL="INFO")
    assert logging.getLogger("rtsp-streaming").handlers
    assert logging.getLogger("rtsp-streaming.streaming.manager").isEnabledFor(logging.INFO)
    assert config.logger.isEnabledFor(logging.INFO)


def test_inference_logs_follow_app_logging(monkeypatch):
    """추론 코드는 모듈 이름(app.*)과 inference.worker.* 로 로그를 남긴다 — 앱 로거만 켜면 그 INFO 가 조용히 사라진다."""
    _reload_config(monkeypatch, LOG_LEVEL="INFO")
    for name in ("app.inference.worker", "inference.worker.yolo26n.pt"):
        assert logging.getLogger(name).isEnabledFor(logging.INFO)
        assert logging.getLogger(name.split(".")[0]).handlers
