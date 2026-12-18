from .context import skip_if_no_torch
from .test_kernel_source_fn import call_mock, temp_kernel_dir  # noqa: F401, temp_kernel_dir is an autouse fixture
from kernel_tuner.core import DeviceInterface, KernelInstance
from kernel_tuner.kernel_sources.kernel_source import KernelSource
import numpy as np
import pytest
from pathlib import Path
import os

try:
    import torch
    torch_present = True
except ImportError:
    pass

KS_FILE = os.path.join(Path(__file__).resolve().parent, "test_kernel_source_fn.py")

# Helper functions ------------------------------

def value_equal(a, b):
    # Torch tensors
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)

    # NumPy arrays
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)

    # Fallback (ints, floats, strings, lists, tuples, dicts)
    return a == b

def get_context():
    params = {'mock_param': 64}
    a = 42
    b = torch.randn(12, device='cuda', dtype=torch.float32)
    args = [a, b]
    ks = KernelSource("mock_kernel", KS_FILE, "generic_python", call_function=call_mock)
    return ks, args, params


# Tests ----------------------------------------------

@skip_if_no_torch
def test_ready_argument_list():
    ks, args, params = get_context()
    dev = DeviceInterface(ks)

    gpu_args = dev.ready_argument_list(args)

    assert len(args) == len(gpu_args)

    # arg 0: python scalar
    assert isinstance(gpu_args[0], int)
    assert gpu_args[0] == args[0]

    # arg 1: torch cuda tensor
    assert isinstance(gpu_args[1], torch.Tensor)
    assert gpu_args[1].is_cuda

    # values equal
    assert torch.allclose(gpu_args[1], args[1])

    # ensure deep copy
    assert gpu_args[1] is not args[1]


@skip_if_no_torch
def test_compile():
    ks, args, params = get_context()

    instance_data = ks.prepare_kernel_instance(
        kernel_options=None,
        params=params,
        grid=None,
        threads=None,
    )
    dev = DeviceInterface(ks)
    instance = KernelInstance(
        name="mock_kernel",
        kernel_source=ks,
        kernel_string=None,
        kernel_fn=instance_data.kernel_fn,
        temp_files=instance_data.temp_files,
        threads=None,
        grid=None,
        params=params,
        arguments=None,
    )
    gpu_args = dev.ready_argument_list(args)

    callable_fn = dev.compile_kernel(instance, verbose=False, gpu_args=gpu_args)

    # The mock function return the mock_param, which should be set to 64.
    assert callable_fn(*args) == 64


@skip_if_no_torch
def test_gpu_kwargs():
    params = {'mock_param': 64}
    a = torch.randn(12, device='cuda', dtype=torch.float32)
    args = [a] # we do not have to specify the kwarg here
    ks = KernelSource("kernel_with_kwarg", KS_FILE, "generic_python", call_function=call_mock)
    dev = DeviceInterface(ks)

    instance_data = ks.prepare_kernel_instance(
        kernel_options=None,
        params=params,
        grid=None,
        threads=None,
    )
    dev = DeviceInterface(ks)
    instance = KernelInstance(
        name="kernel_with_kwarg",
        kernel_source=ks,
        kernel_string=None,
        kernel_fn=instance_data.kernel_fn,
        temp_files=instance_data.temp_files,
        threads=None,
        grid=None,
        params=params,
        arguments=None,
    )
    gpu_args = dev.ready_argument_list(args)
    callable_fn = dev.compile_kernel(instance, verbose=False, gpu_args=gpu_args)

    kwargs = dev.dev._kernel_kwargs(ks.signature, params)
    
    assert kwargs["mock_param"] == 64
    assert callable_fn(*args, **kwargs) == 64



@skip_if_no_torch
def test_ready_argument_list_device_and_strides():
    ks, _, _ = get_context()
    dev = DeviceInterface(ks, device=0)
    # a CUDA tensor with permuted strides, a CPU tensor, and a NumPy array
    permuted = torch.randn(4, 6, device="cuda").t()
    cpu = torch.randn(5)
    array = np.arange(3, dtype=np.float32)

    gpu_args = dev.ready_argument_list([permuted, cpu, array])

    assert all(arg.device == torch.device("cuda", 0) for arg in gpu_args)
    # the copy keeps the layout of the CUDA tensor
    assert gpu_args[0].stride() == permuted.stride()
    assert gpu_args[0] is not permuted and torch.equal(gpu_args[0], permuted)


@skip_if_no_torch
def test_device_argument():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    ks, args, _ = get_context()  # b is created on the default device 0
    current = torch.cuda.current_device()
    try:
        dev = DeviceInterface(ks, device=1)
        assert dev.dev.device_id == 1
        assert torch.cuda.current_device() == 1
        gpu_args = dev.ready_argument_list(args)
        assert gpu_args[1].device == torch.device("cuda", 1)
        assert torch.equal(gpu_args[1].cpu(), args[1].cpu())
    finally:
        torch.cuda.set_device(current)


@pytest.fixture
def two_gpus():
    """Start on device 0 with two GPUs, and make the device that was current before current again afterwards."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    previous = torch.cuda.current_device()
    torch.cuda.set_device(0)
    yield
    torch.cuda.set_device(previous)


def _tune_mock_kernel(**options):
    from kernel_tuner import tune_kernel

    ks_args = [42, torch.zeros(12, device="cuda")]
    return tune_kernel("mock_kernel", KS_FILE, 1, ks_args, {"mock_param": [64, 128]}, lang="generic_python",
                       call_function=call_mock, quiet=True, **options)


@skip_if_no_torch
def test_shutdown_restores_device(two_gpus):
    """The backend makes the requested device current, and the previous device current again when it shuts down."""
    ks, _, _ = get_context()
    dev = DeviceInterface(ks, device=1)
    assert torch.cuda.current_device() == 1
    dev.shutdown()
    assert torch.cuda.current_device() == 0


@skip_if_no_torch
def test_tune_and_run_kernel_restore_device(two_gpus):
    """tune_kernel and run_kernel on another device leave the current device unchanged, also after an error."""
    from kernel_tuner import run_kernel

    results, env = _tune_mock_kernel(device=1)
    assert env["device_name"] == torch.cuda.get_device_name(1)
    assert torch.cuda.current_device() == 0

    _tune_mock_kernel(device=1, parallel_compile=2)
    assert torch.cuda.current_device() == 0

    run_kernel("mock_kernel", KS_FILE, 1, [42, torch.zeros(12, device="cuda")], {"mock_param": 64},
               lang="generic_python", call_function=call_mock, device=1)
    assert torch.cuda.current_device() == 0

    # mock_kernel does not write b, so the outputs do not match the expected outputs
    with pytest.raises(RuntimeError, match="verification failed"):
        _tune_mock_kernel(device=1, answer=[None, torch.ones(12)])
    assert torch.cuda.current_device() == 0


@skip_if_no_torch
def test_backend_shuts_down_when_tuning_fails(monkeypatch):
    """The backend shuts down when tuning raises an exception, to restore the device and stop worker processes."""
    from kernel_tuner.backends.generic_python import GenericPythonFunctions

    shutdowns = []
    original_shutdown = GenericPythonFunctions.shutdown

    def recording_shutdown(self):
        shutdowns.append(self)
        original_shutdown(self)

    monkeypatch.setattr(GenericPythonFunctions, "shutdown", recording_shutdown)
    _tune_mock_kernel()
    assert len(shutdowns) == 1
    with pytest.raises(RuntimeError, match="verification failed"):
        _tune_mock_kernel(answer=[None, torch.ones(12)])
    assert len(shutdowns) == 2


@skip_if_no_torch
def test_start_event_excludes_launch_time():
    import time

    ks, _, _ = get_context()
    dev = DeviceInterface(ks).dev
    x = torch.ones(16, device="cuda")
    x.add_(1)  # load the kernel, as Kernel Tuner runs a kernel before it is benchmarked
    torch.cuda.synchronize()
    dev.start_event()
    time.sleep(0.0005)  # the host takes 0.5 ms to launch the kernel
    x.add_(1)
    dev.stop_event()
    torch.cuda.synchronize()
    # only the kernel is measured, not the time before it was launched
    assert dev.start.elapsed_time(dev.end) < 0.25
