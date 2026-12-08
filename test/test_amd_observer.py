import importlib
import sys

import pytest


def test_amdsmi_from_rocm(tmp_path, monkeypatch):
    """Without an installed amdsmi, the copy that comes with ROCm (in share/amd_smi) is imported."""
    try:
        import amdsmi  # noqa: F401

        pytest.skip("amdsmi is installed")
    except ImportError:
        pass
    package = tmp_path / "rocm" / "share" / "amd_smi" / "amdsmi"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("FROM_ROCM = True\n")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    path = list(sys.path)
    monkeypatch.setattr(sys, "path", list(path))
    monkeypatch.delitem(sys.modules, "amdsmi", raising=False)
    monkeypatch.delitem(sys.modules, "kernel_tuner.observers.amd", raising=False)

    amd = importlib.import_module("kernel_tuner.observers.amd")
    assert amd.amdsmi.FROM_ROCM

    monkeypatch.delitem(sys.modules, "amdsmi")
    monkeypatch.setattr(sys, "path", list(path))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "missing"))
    with pytest.raises(ImportError, match="comes with ROCm"):
        amd._import_amdsmi()
