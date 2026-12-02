
import uuid
from unittest import mock

import pytest

import kernel_tuner
from kernel_tuner.backends import cupy as kt_cupy

from .context import skip_if_no_cupy
from .test_runners import env  # noqa: F401


@skip_if_no_cupy
def test_tune_kernel(env):
    result, _ = kernel_tuner.tune_kernel(*env, lang="cupy", verbose=True)
    assert len(result) > 0


def _mock_cupy(uuid_bytes):
    """Make a fake cupy module, so that this test needs no GPU."""
    cp = mock.MagicMock()
    cp.cuda.Device.return_value.attributes = {"MaxThreadsPerBlock": 1024}
    cp.cuda.runtime.getDeviceProperties.return_value = {"uuid": uuid_bytes}
    return cp


def _mock_runtime_info(*args):
    return "Device 0 Name : Fake GPU\nDevice 0 PCI Bus ID : 0000:00:00.0\n"


@pytest.mark.parametrize(
    "uuid_bytes, expected",
    [
        (bytes.fromhex("1eed7047720e7d2e45614205587600d0"), "1eed7047-720e-7d2e-4561-4205587600d0"),
        # CuPy stops at the first zero byte of this UUID
        (bytes.fromhex("1eed7047720e7d2e456142055876"), None),
        (b"", None),
    ],
)
def test_device_uuid(uuid_bytes, expected):
    """The device UUID is valid, or None if CuPy returns less than 16 bytes."""
    with (
        mock.patch.object(kt_cupy, "cp", _mock_cupy(uuid_bytes)),
        mock.patch.object(kt_cupy, "get_runtime_info", _mock_runtime_info, create=True),
    ):
        dev = kt_cupy.CupyFunctions(0)

    assert dev.env["uuid"] == expected
    if expected is not None:
        assert str(uuid.UUID(dev.env["uuid"])) == expected
