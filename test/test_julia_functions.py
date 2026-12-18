from warnings import warn
import numpy as np
import pytest

from kernel_tuner import run_kernel, tune_kernel
from kernel_tuner.backends.julia import (
    JuliaFunctions,
    chosen_julia_backend,
    detect_julia_gpu_backends,
    julia_backend_name,
)
from kernel_tuner.backends.julia_helper import backend_map
from kernel_tuner.core import KernelInstance, KernelSource

from .test_runners import env  # noqa: F401
from .context import skip_if_no_julia


kernel_name = "vector_add!"
kernel_string = r"""
    using KernelAbstractions

    @kernel function vector_add!(
        c, a, b, n, ::Val{block_size_x} = Val(128)
    ) where {block_size_x}
        i = @index(Global)
        if i <= n
            c[i] = a[i] + b[i]
        end
    end
    """

axpy_kernel_name = "axpy!"
axpy_kernel_string = r"""
    using KernelAbstractions

    @kernel function axpy!(
        c, a, b, alpha::Float32, n, ::Val{block_size_x} = Val(128)
    ) where {block_size_x}
        i = @index(Global)
        if i <= n
            c[i] += alpha * a[i] + b[i]
        end
    end
    """


@skip_if_no_julia
def test_backend_names():
    """The backends are detected and named as the GPUDiscovery.jl platforms, which also resolves the aliases."""
    backends = detect_julia_gpu_backends()
    assert backends[-1] == "cpu"
    assert all(backend in backend_map for backend in backends)
    aliases = {
        "CUDA": "cuda", "nvidia": "cuda", "AMD": "rocm", "hip": "rocm", "Intel": "oneapi", "apple": "metal",
        "CPU": "cpu",
    }
    for alias, backend in aliases.items():
        assert julia_backend_name(alias) == backend
    with pytest.raises(ValueError):
        julia_backend_name("not-a-platform")


@skip_if_no_julia
def test_float_types():
    """The floating-point types of the device come from GPUDiscovery.jl's table, from low to high precision."""
    dev = JuliaFunctions(0)
    float_types = dev.float_types()
    assert "Float32" in float_types
    order = ["Float16", "BFloat16", "Float32", "Float64"]
    assert float_types == [t for t in order if t in float_types]
    if dev.backend_name == "metal":
        assert "Float64" not in float_types


@skip_if_no_julia
def test_ready_argument_list():
    """Ensure Julia backend correctly converts arguments into Julia objects."""
    from juliacall import ValueBase

    size = 1000
    a = np.int32(75)
    b = np.random.randn(size).astype(np.float32)
    c = np.zeros_like(b)

    arguments = [c, a, b]

    dev = JuliaFunctions(0)
    gpu_args = dev.ready_argument_list(arguments)

    # Julia Array maps back through PythonCall as pyjl_pointer-like proxies
    # Scalars remain scalars
    assert isinstance(gpu_args[0], ValueBase)  # Julia GPU Array proxy
    assert isinstance(gpu_args[1], (int, np.int32))  # scalar unchanged
    assert isinstance(gpu_args[2], ValueBase)  # Julia GPU Array proxy


@skip_if_no_julia
def test_compile():
    """Check that Julia kernel code successfully compiles."""
    kernel_sources = KernelSource(kernel_name, kernel_string, "julia")
    kernel_instance = KernelInstance(kernel_name, kernel_sources, kernel_string, [], None, None, dict(), [])

    dev = JuliaFunctions(0)

    try:
        dev.compile(kernel_instance)
    except Exception as e:
        pytest.fail("Did not expect any exception: " + str(e))


@skip_if_no_julia
def test_compile_defines_kernel_module_once():
    """The kernel source is evaluated once per source, in a module that is not bound in Julia's Main."""
    from kernel_tuner.backends import julia

    kernel_sources = KernelSource(kernel_name, kernel_string, "julia")
    dev = JuliaFunctions(0)
    functions = []
    for block_size_x in (32, 64):
        params = dict(block_size_x=block_size_x)
        kernel_instance = KernelInstance(kernel_name, kernel_sources, kernel_string, [], None, None, params, [])
        kernel = dev.compile(kernel_instance)
        assert kernel.params == (block_size_x,)
        functions.append(kernel.function)
    assert len(dev.kernel_modules) == 1
    assert julia.jl.seval("===")(*functions)  # the same Julia function, specialized on the parameters at launch

    # the backend defines nothing in the user's Main
    main_names = [str(name) for name in julia.jl.seval("names(Main; all=true)")]
    for name in ("KernelTunerHelper", "KernelTunerUserKernel", "dest_tmp", "src_tmp", "tmp_arr"):
        assert name not in main_names


@pytest.mark.parametrize(
    "using, expected",
    [("using CUDA", "cuda"), ("using AMDGPU", "amd"), ("using oneAPI", "intel"), ("using Metal", "metal")],
)
def test_infer_julia_backend(using, expected):
    """The Julia backend is inferred from the package that the kernel source loads."""
    kernel_source = KernelSource(kernel_name, f"{using}\n{kernel_string}", "julia")
    assert kernel_source.infer_julia_backend() == expected
    with pytest.raises(ValueError):
        KernelSource(kernel_name, kernel_string, "julia").infer_julia_backend()


@skip_if_no_julia
def test_tune_kernel(env):
    """Run a minimal Julia kernel tuner example."""
    env[0] = kernel_name
    env[1] = kernel_string
    env[4] = list(env[4].items()) # convert from a dict to a list of tuples to preserve order

    result, _ = tune_kernel(*env, lang="julia", verbose=True)

    assert len(result) > 0
    for r in result:
        if '__error__' in r:
            continue  # Skip configurations that failed to compile or run
        assert "time" in r
        assert r["time"] > 0

def _metal_reports_gpu_metrics():
    """Whether powermetrics measures the GPU, which it does not for a virtual GPU."""
    from kernel_tuner.observers.metal import MetalDevice

    return MetalDevice().reports_gpu_metrics()


@skip_if_no_julia
@pytest.mark.parametrize("env", [100, 100000000], indirect=True)    # test with a larger problem size to ensure that we can measure meaningful power and energy usage
def test_tune_kernel_observers(env):
    """Run a minimal Julia kernel tuner example with observers."""
    env[0] = kernel_name
    env[1] = kernel_string
    env[4] = list(env[4].items()) # convert from a dict to a list of tuples to preserve order
    size = env[2]

    # create an observer based on the backend that is used: the chosen one (e.g. with GPUDISCOVERY_PLATFORM),
    # otherwise the detected one
    backend = chosen_julia_backend() or detect_julia_gpu_backends()[0]
    if backend.lower() == "metal" and not _metal_reports_gpu_metrics():
        # e.g. the virtual GPU of the macOS runners of GitHub Actions: Metal works, but there is nothing to measure
        observers = []
        expected_observables = []
    elif backend.lower() == "metal":
        from kernel_tuner.observers.metal import MetalObserver, SUPPORTED_OBSERVABLES, FIELD_TYPE_MAP
        observers = [MetalObserver(observables=SUPPORTED_OBSERVABLES)]
        expected_observables = SUPPORTED_OBSERVABLES
    elif backend.lower() == "cuda":
        from kernel_tuner.observers.julia_nvml import JuliaNVMLObserver, SUPPORTED_OBSERVABLES, FIELD_TYPE_MAP
        # gr_voltage is not supported on all GPUs
        expected_observables = [o for o in SUPPORTED_OBSERVABLES if o != "gr_voltage"]
        observers = [JuliaNVMLObserver(observables=expected_observables)]
    else:
        observers = []
        expected_observables = []

    # tune the kernel with the observers
    result, _ = tune_kernel(*env, observers=observers, lang="julia", verbose=True)

    # Define the numerical observables
    expected_numerical_observables = [o for o in expected_observables if FIELD_TYPE_MAP[o] in [int, float]] or []

    # check that the results contain the expected observables
    assert len(result) > 0
    for r in result:
        if '__error__' in r:
            continue  # Skip configurations that failed to compile or run
        assert "time" in r
        assert r["time"] > 0
        for observable in expected_observables:
            assert observable in r, f"Expected {observable=} not found in config {r}"
        for observable in expected_numerical_observables:
            assert isinstance(r[observable], (int, float))
            if size >= 100000000:  # only check for positive values if the problem size is large enough to produce meaningful measurements
                assert r[observable] > 0, f"Expected {observable=} to be > 0 in config {r}"


@pytest.fixture
def axpy_env():
    """Arguments and expected output for a kernel that accumulates into c for the first n elements only."""
    size = 1000
    rng = np.random.default_rng(42)
    a = rng.standard_normal(size).astype(np.float32)
    b = rng.standard_normal(size).astype(np.float32)
    c = rng.standard_normal(size).astype(np.float32)
    alpha = np.float32(2.5)
    n = np.int32(900)

    expected = c.copy()
    expected[:n] += alpha * a[:n] + b[:n]

    return size, [c, a, b, alpha, n], expected


def to_julia_array(arr):
    """Convert a numpy array into a Julia Vector{Float32}."""
    from juliacall import Main as jl

    return jl.seval("x -> Vector{Float32}(x)")(arr)


@skip_if_no_julia
@pytest.mark.parametrize("input_type", ["numpy", "julia"])
def test_run_kernel_arguments_roundtrip(axpy_env, input_type):
    """Check that arrays and scalars are passed to and from a Julia kernel correctly."""
    size, args, expected = axpy_env
    host_args = [np.copy(arg) for arg in args]
    if input_type == "julia":
        args[:3] = [to_julia_array(arg) for arg in args[:3]]

    result = run_kernel(axpy_kernel_name, axpy_kernel_string, size, args, [("block_size_x", 128)], lang="julia")

    assert all(isinstance(r, np.ndarray) for r in result[:3])
    assert np.allclose(result[0], expected, atol=1e-6)
    # elements beyond n are only correct if n was passed correctly
    assert np.array_equal(result[0][args[4]:], host_args[0][args[4]:])
    assert np.array_equal(result[1], host_args[1])
    assert np.array_equal(result[2], host_args[2])
    assert result[3] == host_args[3]
    assert result[4] == host_args[4]
    # the user's arguments are not modified
    for arg, host_arg in zip(args, host_args):
        assert np.array_equal(np.asarray(arg), host_arg)


@skip_if_no_julia
@pytest.mark.parametrize("input_type", ["numpy", "julia"])
@pytest.mark.parametrize("answer_type", ["numpy", "julia"])
def test_tune_kernel_verifies_answer(axpy_env, input_type, answer_type):
    """Check output verification with numpy and Julia arrays, output is reset between configurations."""
    size, args, expected = axpy_env
    if input_type == "julia":
        args[:3] = [to_julia_array(arg) for arg in args[:3]]
    if answer_type == "julia":
        expected = to_julia_array(expected)
    answer = [expected, None, None, None, None]
    tune_params = [("block_size_x", [64, 128, 256])]

    result, _ = tune_kernel(
        axpy_kernel_name, axpy_kernel_string, size, args, tune_params, lang="julia", answer=answer, atol=1e-6
    )

    assert len(result) == 3
    assert all("__error__" not in r for r in result)


@skip_if_no_julia
def test_tune_kernel_detects_wrong_answer(axpy_env, tmp_path, monkeypatch):
    """Check that output verification fails when the kernel output does not match the answer."""
    monkeypatch.chdir(tmp_path)  # a failed verification leaves the kernel source file behind
    size, args, expected = axpy_env
    answer = [expected + 1, None, None, None, None]

    with pytest.raises(RuntimeError, match="verification failed"):
        tune_kernel(
            axpy_kernel_name, axpy_kernel_string, size, args, [("block_size_x", [64])], lang="julia", answer=answer
        )


@skip_if_no_julia
@pytest.mark.parametrize("backend", ["cpu", "default"])
@pytest.mark.parametrize("grid_div_x, expected", [(None, 1000), (["block_size_x", "work_per_thread"], 250)])
def test_ndrange_skips_extra_work_items(backend, grid_div_x, expected):
    """As in KernelAbstractions, the work items beyond the problem are skipped, so a kernel needs no bounds check."""
    kernel_string = r"""
    using KernelAbstractions

    @kernel function mark!(A, ::Val{block_size_x} = Val(256), ::Val{work_per_thread} = Val(1)) where {block_size_x, work_per_thread}
        i = @index(Global)
        @inbounds A[i] = 1  # no bounds check: the array is larger than the problem, to count the work items
    end
    """
    a = np.zeros(1024, dtype=np.float32)
    params = [("block_size_x", 256), ("work_per_thread", 4)]
    compiler_options = ["cpu"] if backend == "cpu" else None
    result = run_kernel(
        "mark!", kernel_string, (1000,), [a], params, lang="julia", grid_div_x=grid_div_x,
        compiler_options=compiler_options,
    )
    # whole workgroups of 256 work items are launched (4 resp. 1), of which only the `expected` ones run
    assert int(result[0].sum()) == expected


@skip_if_no_julia
def test_has_preferences():
    """The Julia preferences of a package are compared with the given values, in which case they need no update."""
    dev = JuliaFunctions(0)
    assert not dev.has_preferences("ROCm_Runtime", {"local": "a value that is never set"})
    assert dev.has_preferences("ROCm_Runtime", {})
    assert not dev.has_preferences("NotAPreferencePackage", {})
