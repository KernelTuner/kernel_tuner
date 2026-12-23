"""Tests for the helpers of the HIP backend that do not need a GPU or hip-python."""

import types

import pytest

from kernel_tuner.backends.hip import util


class FakeProps:
    """Stand-in for hip.hipDeviceProp_t"""

    name = b"fake gpu"


def fake_hip_python_before_10():
    """hip-python before 10: the caller passes in the object that gets filled in"""

    def hipGetDeviceProperties(props, device):
        props.name = b"old gpu %d" % device
        return (0,)

    return types.SimpleNamespace(
        hipError_t=type("hipError_t", (), {}),
        hipDeviceProp_t=FakeProps,
        hipGetDeviceProperties=hipGetDeviceProperties,
    )


def fake_hip_python_10():
    """hip-python 10: the call returns a new object with str properties"""

    def hipGetDeviceProperties(device):
        props = FakeProps()
        props.name = "new gpu %d" % device
        return (0, props)

    return types.SimpleNamespace(
        hipError_t=type("hipError_t", (), {}),
        hipDeviceProp_t=FakeProps,
        hipGetDeviceProperties=hipGetDeviceProperties,
    )


def test_get_device_properties_hip_python_10(monkeypatch):
    monkeypatch.setattr(util, "hip", fake_hip_python_10())
    assert util.get_device_properties(1).name == "new gpu 1"


def test_get_device_properties_before_hip_python_10(monkeypatch):
    monkeypatch.setattr(util, "hip", fake_hip_python_before_10())
    assert util.get_device_properties(2).name == b"old gpu 2"


def test_get_device_properties_keeps_other_errors(monkeypatch):
    """Only the signature of the call selects the old form. Other errors are not hidden."""
    fake = fake_hip_python_10()

    def failing(device):
        raise RuntimeError("no device")

    fake.hipGetDeviceProperties = failing
    monkeypatch.setattr(util, "hip", fake)
    with pytest.raises(RuntimeError, match="no device"):
        util.get_device_properties(0)


@pytest.mark.parametrize("value", [b"gfx1201", "gfx1201"])
def test_to_str(value):
    assert util.to_str(value) == "gfx1201"
