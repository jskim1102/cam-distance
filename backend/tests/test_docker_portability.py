"""Docker clone portability contracts for Linux, macOS, and Windows hosts."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_shell_entrypoint_is_normalized_and_invoked_through_posix_shell() -> None:
    dockerfile = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")

    assert "COPY --chmod=0755 docker-entrypoint.sh /app/docker-entrypoint.sh" in dockerfile
    assert "replace(b'\\r\\n', b'\\n')" in dockerfile
    assert "removeprefix(b'\\xef\\xbb\\xbf')" in dockerfile
    assert 'ENTRYPOINT ["/bin/sh", "/app/docker-entrypoint.sh"]' in dockerfile


def test_compose_uses_public_backend_and_builds_frontend_with_client_settings() -> None:
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    backend, frontend = services["backend"], services["frontend"]
    # 미리 만든 이미지를 받지 않는다 — 이 PC 에서 빌드하고 이름은 compose 기본값 그대로 (2026-11-24 ghcr 폐지).
    assert backend["build"]["context"] == "./backend"
    assert "image" not in backend
    assert "pull_policy" not in backend
    assert frontend["pull_policy"] == "build"
    assert "http://127.0.0.1:8000/api/health" in backend["healthcheck"]["test"][-1]
    assert "http://127.0.0.1/" in frontend["healthcheck"]["test"]
    assert frontend["depends_on"]["backend"]["condition"] == "service_healthy"


def test_backend_weights_directory_uses_persistent_volume() -> None:
    backend = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["backend"]
    assert backend["environment"]["YOLO_WEIGHTS_DIR"] == "/app/models"
    assert "yolo_weights:/app/models" in backend["volumes"]


def test_only_gpu_overlay_reserves_devices() -> None:
    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    overlay = yaml.safe_load((ROOT / "docker-compose.gpu.yml").read_text())
    assert "deploy" not in base["services"]["backend"]
    resources = overlay["services"]["backend"]["deploy"]["resources"]
    assert resources["reservations"]["devices"][0]["capabilities"] == ["gpu"]


def test_git_forces_lf_for_shell_scripts() -> None:
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")

    assert "* text=auto eol=lf" in attributes
    assert "*.sh text eol=lf" in attributes


def test_native_dev_runner_syncs_backend_requirements_before_launch() -> None:
    """requirements가 바뀐 기존 venv로 서버를 띄워 런타임 import가 빠지는 회귀를 막는다."""
    dev_script = (ROOT / "dev.sh").read_text(encoding="utf-8")

    install = 'backend/.venv/bin/python -m pip install -r "$req"'
    remove_gui_opencv = 'backend/.venv/bin/python -m pip uninstall -y opencv-python'
    restore_headless = (
        "backend/.venv/bin/python -m pip install --no-deps --force-reinstall "
        "opencv-python-headless==4.13.0.92"
    )
    assert 'local req=backend/requirements.txt' in dev_script
    assert 'sha256sum "$req"' in dev_script
    assert dev_script.index(install) < dev_script.index(remove_gui_opencv)
    assert dev_script.index(remove_gui_opencv) < dev_script.index(restore_headless)
    assert dev_script.index(restore_headless) < dev_script.index("\n    pre_up\n")
    assert dev_script.index("\n    pre_up\n") < dev_script.index('setsid bash -c')
