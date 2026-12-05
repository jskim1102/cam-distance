"""main.py 배선 · 검출 WebSocket · 카메라별 추론 설정 — 이 모듈만의 추가분을 동작으로 고정한다.

정본 rtsp-streaming 에는 없는 시험이다 (정본에는 추론 · WebSocket 이 없다).
서버를 띄우지 않는다 — TestClient, 임시 DB, 추론 매니저 · 동기화 루프는 가짜.
test_ipcam_crud.py 는 라우터만 따로 마운트하므로 main.py 에서 줄이 빠져도 잡지 못한다.
"""

import json
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.websockets import WebSocketDisconnect

from app import config, main
from app.database import Base
from app.inference import models_dir
from app.inference.worker import InferenceResult
from app.models import IpCam
from app.streaming.manager import StreamManager

STREAM_KEY = "cam_distance__ipcam-0a1b2c3d"
SOURCE_ID = f"ipcam-{STREAM_KEY}"
RTSP_URL = "rtsp://user:pass@10.0.0.1/stream"


@pytest.fixture()
def cam_db(tmp_path):
    """카메라 1대가 든 임시 DB — 검출 WS 는 Depends 가 아니라 SessionLocal 을 직접 연다."""
    engine = create_engine(f"sqlite:///{tmp_path / 'ipcam.db'}", connect_args={"check_same_thread": False})
    TestSession = sessionmaker(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestSession() as db:
        db.add(IpCam(name="cam", rtsp_url=RTSP_URL, stream_key=STREAM_KEY))
        db.commit()
    with patch("app.database.SessionLocal", TestSession):
        yield
    engine.dispose()


@pytest.fixture()
def sm():
    """ipcam.py 가 부르는 추론 매니저를 가짜로 — 실제 RTSP 캡처 · 워커를 띄우지 않는다."""
    with patch("app.ipcam.stream_manager") as manager:
        manager.start_capture.return_value = True
        manager.get_source_latest_detections.return_value = None
        yield manager


# ─── main.py 배선 ───


def test_main_app_mounts_streaming_inference_and_calibration_routes() -> None:
    paths = {route.path for route in main.app.routes}

    assert "/api/ipcams" in paths
    assert "/api/ipcams/events" in paths
    assert "/api/ipcams/{stream_key}/ws" in paths
    assert "/api/ipcams/{stream_key}/inference" in paths
    assert "/api/ipcams/{stream_key}/calibration" in paths
    assert "/internal/mediamtx/hook" in paths
    assert "/api/inference/config" in paths
    assert "/api/inference/weights" in paths
    assert "/api/health" in paths
    assert "/api/config" in paths


def test_removed_stats_route_is_not_mounted() -> None:
    """상태 폴링 `/stats` 는 SSE(`/events`)로 바뀌며 지워졌다 — 되살아나면 화면이 옛 길을 쓴다."""
    paths = {route.path for route in main.app.routes}

    assert "/api/ipcams/{stream_key}/stats" not in paths


def test_lifespan_runs_inference_manager_and_sync_loop() -> None:
    """기동 때 추론 매니저와 동기화 루프를 켜고, 종료 때 루프를 깨우고 추론을 정리한다."""
    sync_started = threading.Event()
    seen: dict[str, threading.Event] = {}

    def fake_sync_loop(stop: threading.Event, session_factory) -> None:
        seen["stop"] = stop
        sync_started.set()

    with patch("app.main.init_db") as init_db, \
         patch("app.main.stream_manager") as manager, \
         patch("app.main.run_sync_loop", side_effect=fake_sync_loop):
        with TestClient(main.app):
            assert sync_started.wait(timeout=2)
            init_db.assert_called_once_with()
            manager.startup.assert_called_once_with()
            manager.shutdown.assert_not_called()
            assert not seen["stop"].is_set()

        manager.shutdown.assert_called_once_with()
        assert seen["stop"].is_set()


def test_inference_config_route_returns_manager_status() -> None:
    status = {
        "enabled": True,
        "model": "yolo26x.pt",
        "conf_threshold": 0.25,
        "device": "cpu",
        "gpu_util_target": 0.8,
        "gpu_util_duty": 0.0,
    }
    manager = MagicMock()
    manager.get_inference_config.return_value = status

    with patch("app.inference_api.stream_manager", manager):
        resp = TestClient(main.app).get("/api/inference/config")

    assert resp.status_code == 200
    assert resp.json() == status


# ─── 검출 WebSocket ───


def test_detection_ws_rejects_unknown_stream_key(cam_db, sm) -> None:
    client = TestClient(main.app)

    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/api/ipcams/cam_distance__ipcam-ffffffff/ws"):
            pass

    assert closed.value.code == 1008
    sm.start_capture.assert_not_called()


def test_detection_ws_starts_capture_and_stops_it_on_disconnect(cam_db, sm) -> None:
    client = TestClient(main.app)

    with client.websocket_connect(f"/api/ipcams/{STREAM_KEY}/ws"):
        pass

    sm.start_capture.assert_called_once_with(SOURCE_ID, RTSP_URL)
    sm.stop_capture.assert_called_once_with(SOURCE_ID)


def test_detection_ws_closes_when_capture_cannot_start(cam_db, sm) -> None:
    """RTSP 가 안 열리면 1011 로 닫는다 — start_capture 가 뷰어 수를 이미 되돌렸으므로 stop_capture 는 부르지 않는다."""
    sm.start_capture.return_value = False
    client = TestClient(main.app)

    with client.websocket_connect(f"/api/ipcams/{STREAM_KEY}/ws") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()

    assert closed.value.code == 1011
    sm.stop_capture.assert_not_called()


def test_detection_ws_sends_a_new_detection_once_as_json(cam_db, sm) -> None:
    """새 검출만 JSON 으로 보낸다 — 같은 timestamp 는 다시 보내지 않는다.

    보내는 쪽(send_text)을 가로챈다 — 시험 클라이언트의 receive_text 는 제한 시간이 없어,
    송출이 빠지면 실패가 아니라 멈춘다.
    """
    result = InferenceResult(source_id=SOURCE_ID, timestamp=12.5, frame_w=640, frame_h=360)
    # 같은 결과를 세 번 돌려준 뒤 연결이 끊긴 것으로 한다 — 루프가 여러 바퀴 돌아야 중복 제거를 볼 수 있다.
    sm.get_source_latest_detections.side_effect = [result, result, result, WebSocketDisconnect()]
    client = TestClient(main.app)

    with patch("app.ipcam.CAPTURE_INTERVAL", 0.01):
        with patch("app.ipcam.WebSocket.send_text", new_callable=AsyncMock) as send_text:
            with client.websocket_connect(f"/api/ipcams/{STREAM_KEY}/ws"):
                # 서버 루프가 네 번째 호출(끊김)까지 돌 때까지 연결을 연다 — 바로 닫으면 루프가 한 바퀴만 돈다.
                deadline = time.monotonic() + 5
                while sm.get_source_latest_detections.call_count < 4 and time.monotonic() < deadline:
                    time.sleep(0.01)

    assert sm.get_source_latest_detections.call_count == 4
    sm.get_source_latest_detections.assert_called_with(SOURCE_ID)
    send_text.assert_awaited_once()
    assert json.loads(send_text.await_args.args[0]) == {
        "type": "detections",
        "timestamp": 12.5,
        "frame": {"w": 640, "h": 360},
        "items": [],
    }


# ─── 카메라별 추론 설정 API ───


def test_put_inference_applies_each_given_field_to_the_camera_source(cam_db, monkeypatch, tmp_path) -> None:
    """워커를 띄우지 않은 진짜 매니저로 확인한다 — 설정은 `ipcam-<stream_key>` 에 걸린다.

    이 모듈은 활성 모델 하나만 받는다 — 다른 모델 이름은 400 이다.
    """
    monkeypatch.setattr(config, "WEIGHTS_DIR", tmp_path)  # 올린 가중치가 없는 상태 — 활성 모델 = 기본 공식 모델
    active = models_dir.get_active_model_names()
    manager = StreamManager()
    client = TestClient(main.app)

    with patch("app.ipcam.stream_manager", manager):
        before = client.get(f"/api/ipcams/{STREAM_KEY}/inference")
        after = client.put(
            f"/api/ipcams/{STREAM_KEY}/inference",
            json={"enabled": False, "conf_threshold": 0.3, "models": active},
        )
        partial = client.put(f"/api/ipcams/{STREAM_KEY}/inference", json={"enabled": True})
        wrong_model = client.put(f"/api/ipcams/{STREAM_KEY}/inference", json={"models": ["other.pt"]})

    assert before.json() == {"enabled": True, "conf_threshold": None, "models": active}
    assert after.status_code == 200
    assert after.json() == {"enabled": False, "conf_threshold": 0.3, "models": active}
    # 빠진 칸은 그대로 둔다.
    assert partial.json() == {"enabled": True, "conf_threshold": 0.3, "models": active}
    assert wrong_model.status_code == 400
    assert manager.is_source_inference_enabled(SOURCE_ID) is True
    assert manager.get_source_conf_threshold(SOURCE_ID) == 0.3
    assert manager.get_source_models(SOURCE_ID) == active


def test_put_inference_rejects_unregistered_stream_key(cam_db, sm) -> None:
    resp = TestClient(main.app).put(
        "/api/ipcams/cam_distance__ipcam-ffffffff/inference", json={"enabled": False}
    )

    assert resp.status_code == 404
    sm.set_source_inference_enabled.assert_not_called()
