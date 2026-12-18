from kernel_tuner.backends.julia_helper import (
    LOCAL_ROCM_ENV,
    ROCM_RUNTIME,
    find_local_rocm,
    local_rocm_preferences,
)


def test_local_rocm_preferences(tmp_path, monkeypatch):
    """AMDGPU.jl uses a local ROCm if one is found ("auto"), always ("yes") or never ("no")."""
    for var in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    expected = {name: {"local": "true"} for name in ROCM_RUNTIME}
    local = find_local_rocm()  # e.g. /opt/rocm on a machine with ROCm

    assert local_rocm_preferences() == (None if local is None else expected)
    monkeypatch.setenv(LOCAL_ROCM_ENV, "yes")
    assert local_rocm_preferences() == expected
    monkeypatch.setenv(LOCAL_ROCM_ENV, "no")
    assert local_rocm_preferences() is None

    (tmp_path / "rocm" / "lib").mkdir(parents=True)
    (tmp_path / "rocm" / "lib" / "libamdhip64.so.6").touch()
    assert find_local_rocm() == str(tmp_path / "rocm")
    monkeypatch.setenv(LOCAL_ROCM_ENV, "auto")
    assert local_rocm_preferences() == expected
