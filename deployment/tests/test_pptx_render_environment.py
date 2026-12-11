"""The PPTX renderer must keep every LibreOffice write under /tmp (Lambda's only writable path)."""

import importlib.util
import sys
import tempfile
import types
from pathlib import Path

import pytest

HANDLER = Path(__file__).resolve().parents[1] / "lambdas" / "containers" / "pptx_processor" / "lambda_handler.py"
sys.path.insert(0, str(HANDLER.parent))  # pptx_scene sits beside the handler in the image


def _load():
    pytest.importorskip("lxml")
    pytest.importorskip("defusedxml")
    for name in ("boto3", "fitz", "pptx", "pptx.enum", "pptx.enum.shapes", "PIL", "foundation"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                sys.modules[name] = types.ModuleType(name)
    sys.modules["pptx"].Presentation = getattr(sys.modules["pptx"], "Presentation", object)
    sys.modules["pptx.enum.shapes"].MSO_SHAPE_TYPE = getattr(sys.modules["pptx.enum.shapes"], "MSO_SHAPE_TYPE", object)
    sys.modules["PIL"].Image = getattr(sys.modules["PIL"], "Image", object)
    sys.modules["foundation"].job_state = getattr(sys.modules["foundation"], "job_state", object)
    sys.modules["foundation"].call_log = getattr(sys.modules["foundation"], "call_log", object)
    sys.modules["foundation"].operation_state = getattr(sys.modules["foundation"], "operation_state", object)
    spec = importlib.util.spec_from_file_location("pptx_handler_under_test", HANDLER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["pptx_handler_under_test"] = module
    spec.loader.exec_module(module)
    return module


def test_libreoffice_home_and_profile_are_under_tmp(tmp_path, monkeypatch):
    module = _load()
    monkeypatch.setattr(module, "LIBREOFFICE_HOME", str(tmp_path / "lo"))
    env = module.libreoffice_env()
    root = str(tmp_path / "lo")
    assert env["HOME"] == root
    for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        assert env[name].startswith(root) and Path(env[name]).is_dir()
    render_temp = Path(tempfile.gettempdir()) / "pptx-render-test"
    command = module.libreoffice_command(render_temp / "source.pptx", str(render_temp))
    assert f"-env:UserInstallation=file://{root}/profile" in command
    assert "--headless" in command and "--convert-to" in command
