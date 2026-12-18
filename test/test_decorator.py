"""Tests for kernel_tuner.decorator.autotune and the wisdom files in which it stores tuning results."""

import importlib
import json
import warnings

import pytest

import kernel_tuner
from kernel_tuner import autotune
from kernel_tuner.decorator import AutotunedKernel, _configs_to_search_space, _Launch, _TuningCallFunction
from kernel_tuner.kernel_sources.kernel_source_fn import KernelSourceFn
from kernel_tuner.utils import wisdom

from .context import (
    skip_if_no_cupy,
    skip_if_no_cute,
    skip_if_no_cutile,
    skip_if_no_numba_cuda,
    skip_if_no_taichi,
    skip_if_no_tilelang,
    skip_if_no_tilus,
    skip_if_no_torch,
    skip_if_no_triton,
    skip_if_no_warp,
)

# every DSL needs Torch with a CUDA device, which the generic_python backend uses for memory and timing
dsls = [
    pytest.param("triton", marks=[skip_if_no_torch, skip_if_no_triton]),
    pytest.param("numba", marks=[skip_if_no_torch, skip_if_no_numba_cuda]),
    pytest.param("cupyx", marks=[skip_if_no_torch, skip_if_no_cupy]),
    pytest.param("warp", marks=[skip_if_no_torch, skip_if_no_warp]),
    pytest.param("taichi", marks=[skip_if_no_torch, skip_if_no_taichi]),
    pytest.param("cute", marks=[skip_if_no_torch, skip_if_no_cute]),
    pytest.param("tilus", marks=[skip_if_no_torch, skip_if_no_tilus]),
    pytest.param("tilelang", marks=[skip_if_no_torch, skip_if_no_tilelang]),
    pytest.param("cutile", marks=[skip_if_no_torch, skip_if_no_cutile]),
]


def kernel_module(dsl):
    """Import the module with the autotuned kernel of a DSL, these import their DSL."""
    module = importlib.import_module(f".generic_python_kernels.autotuned.{dsl}_kernel", package=__package__)
    if getattr(module, "requires_skip", None):
        pytest.skip(module.requires_skip)
    return module


def fresh_kernel(module, **options):
    """Decorate the DSL kernel of a module again, so that every test starts without tuning results."""
    return autotune(**{**module.AUTOTUNE, **options})(module.vector_add.kernel)


def vectors(n):
    import torch

    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    c = torch.zeros(n, device="cuda")
    return c, a, b


def launch_and_check(module, kernel, n, launch=None):
    import torch

    c, a, b = vectors(n)
    (launch or module.launch)(kernel, c, a, b, n)
    torch.cuda.synchronize()
    assert torch.allclose(c, a + b)


# tests that do not need a GPU ----------------------------------------------------------------------------------


def test_configs_to_search_space_dicts():
    tune_params, restriction = _configs_to_search_space([{"x": 1, "y": 8}, {"x": 4, "y": 16}, {"x": 4, "y": 8}])
    assert tune_params == {"x": [1, 4], "y": [8, 16]}
    assert restriction({"x": 1, "y": 8})
    assert restriction({"x": 4, "y": 16})
    assert not restriction({"x": 1, "y": 16})


def test_configs_to_search_space_triton_configs():
    class Config:  # the attributes of triton.Config that are used
        def __init__(self, kwargs, num_warps=4, num_stages=3, num_ctas=1, maxnreg=None, pre_hook=None):
            self.kwargs = kwargs
            self.num_warps = num_warps
            self.num_stages = num_stages
            self.num_ctas = num_ctas
            self.maxnreg = maxnreg
            self.pre_hook = pre_hook

    tune_params, restriction = _configs_to_search_space(
        [Config({"BLOCK": 64}, num_warps=2), Config({"BLOCK": 128}, num_stages=4)]
    )
    assert tune_params == {"BLOCK": [64, 128], "num_warps": [2, 4], "num_stages": [3, 4]}
    assert restriction({"BLOCK": 64, "num_warps": 2, "num_stages": 3})
    assert not restriction({"BLOCK": 64, "num_warps": 4, "num_stages": 3})

    # launch options that only some configurations set get the default of Triton for the others
    tune_params, _ = _configs_to_search_space([Config({"BLOCK": 64}, num_ctas=2), Config({"BLOCK": 128})])
    assert tune_params["num_ctas"] == [2, 1]

    with pytest.raises(ValueError):
        _configs_to_search_space([Config({"BLOCK": 64}, pre_hook=lambda args: None)])


def test_configs_to_search_space_errors():
    with pytest.raises(ValueError):
        _configs_to_search_space([{"x": 1}, {"y": 2}])
    with pytest.raises(ValueError):
        _configs_to_search_space([])
    with pytest.raises(TypeError):
        _configs_to_search_space([(1, 2)])


def test_autotune_is_top_level():
    """The decorator is available next to tune_kernel."""
    import kernel_tuner.decorator

    assert kernel_tuner.autotune is kernel_tuner.decorator.autotune
    assert "autotune" in kernel_tuner.__all__


def _plain_kernel(a):
    return a * x  # noqa: F821, x is a tunable parameter


def _plain_vector_kernel(c, a, n):
    return c, a, n * x  # noqa: F821, x is a tunable parameter


def _grid_of_meta(meta):
    return (meta["n"] // meta["block_size_x"],)


def _recording_call_function(kernel_function, args, kwargs, grid, threads, params, launch=None):
    _launches.append((kernel_function, args, kwargs, grid, threads, launch))


_launches = []


def test_tuning_call_function():
    """The tuning call function launches kernels like the user, ignoring the launch dimensions of Kernel Tuner."""
    import pickle

    _launches.clear()
    spec = _Launch(_grid_of_meta, options={"sharedmem": 64})
    call_function = _TuningCallFunction(_recording_call_function, ["c", "a", "b", "n"], None, (128, 1, 1), spec, {})

    params = {"block_size_x": 256}
    call_function("kernel", [1, 2, 3, 4096], {"block_size_x": 256}, (1, 1, 1), (1, 1, 1), params)
    assert _launches == [("kernel", [1, 2, 3, 4096], {"block_size_x": 256}, (16,), (128, 1, 1), {"sharedmem": 64})]

    # the call function can be sent to worker processes when its launch dimensions can be pickled
    copy = pickle.loads(pickle.dumps(call_function))
    copy("kernel", [1, 2, 3, 2048], {}, (1, 1, 1), (1, 1, 1), params)
    assert _launches[-1][3] == (8,)


def test_autotune_objective():
    """The objective that selects the best configuration is taken from the options of tune_kernel."""
    def decorate(**options):
        return autotune({"x": [1]}, call_function=_recording_call_function, **options)(_plain_kernel)

    assert decorate().objective == "time"
    kernel = decorate(objective="GFLOP/s")
    assert (kernel.objective, kernel.objective_higher_is_better) == ("GFLOP/s", True)
    kernel = decorate(objectives={"score": False})
    assert (kernel.objective, kernel.objective_higher_is_better) == ("score", False)

    # objective_higher_is_better is needed for unknown objectives, and only one objective can select the best
    with pytest.raises(ValueError):
        autotune({"x": [1]}, objective="score")
    with pytest.raises(ValueError):
        autotune({"x": [1]}, objectives={"time": False, "energy": False})


@skip_if_no_warp
def test_warp_tunable_dim_takes_precedence(monkeypatch):
    """A tunable parameter dim sets the launch dimensions of Warp kernels, also over the dim of the user's launch."""
    import warp as wp

    from kernel_tuner.utils.call_functions import call_warp

    launches = []
    monkeypatch.setattr(wp, "init", lambda: None)
    monkeypatch.setattr(wp, "launch", lambda kernel, dim, inputs, **options: launches.append((dim, options)))

    # the user's launch (launch is not None): the grid is the dim of wp.launch, unless dim is a tunable parameter
    call_warp("kernel", [], {}, 1000, None, {}, launch={})
    call_warp("kernel", [], {}, 1000, None, {"dim": 64, "block_dim": 32}, launch={})
    # tune_kernel (launch is None): the total number of threads, unless dim is a tunable parameter
    call_warp("kernel", [], {}, (4, 1, 1), (256, 1, 1), {})
    call_warp("kernel", [], {}, (4, 1, 1), (256, 1, 1), {"dim": 64})
    assert launches == [
        (1000, {}),
        (64, {"block_dim": 32}),
        ([1024], {"block_dim": 256}),
        (64, {"block_dim": 256}),
    ]


def test_autotune_rejects_cache():
    """Cache files would reuse the results of one tuning key for all others, wisdom files store results per key."""
    with pytest.raises(ValueError, match="wisdom"):
        autotune({"x": [1]}, cache="results.json")


@pytest.mark.parametrize(
    "option, message",
    [
        ("kernel_name", "decorated kernel"),
        ("kernel_source", "decorated kernel"),
        ("arguments", "arguments of the launch"),
        ("lang", "generic_python"),
        ("answer", "reference"),
        ("problem_size", "grid and threads"),
        ("grid_div_x", "grid and threads"),
        ("block_size_names", "grid and threads"),
        ("device", "current device"),
    ],
)
def test_autotune_rejects_options_it_sets(option, message):
    """Options of tune_kernel that the decorator sets itself, or that would have no effect, are rejected."""
    with pytest.raises(ValueError, match=message):
        autotune({"x": [1]}, **{option: [1]})
    # passing the default value of tune_kernel is allowed, the option is left out as the decorator may pass it itself
    kernel = autotune({"x": [1]}, call_function=_recording_call_function, **{option: None})(_plain_kernel)
    assert option not in kernel.tune_options


def test_autotune_rejects_unknown_options():
    """Options are checked when the decorator is applied, not when the kernel is first launched."""
    with pytest.raises(TypeError, match="iteration"):
        autotune({"x": [1]}, iteration=10)
    autotune({"x": [1]}, iterations=10, strategy="random_sample", strategy_options={"max_fevals": 5}, verify=None)


def test_tuning_key():
    """The key contains the values of the arguments named in key, the shapes of arrays, and the dtypes of arrays."""
    import numpy as np

    kernel = autotune({"x": [1]}, key=["c", "n"], call_function=_recording_call_function)(_plain_vector_kernel)

    def key(c, a, n):
        return kernel._tuning_key((c, a, n), {}, _Launch())

    vector = np.zeros(1024, dtype=np.float32)
    assert key(vector, vector, 1024) == ((1024,), 1024, "float32", "float32")
    # arrays with the same shape and dtype give the same key, other shapes and dtypes do not
    assert key(np.ones(1024, dtype=np.float32), vector.copy(), 1024) == key(vector, vector, 1024)
    assert key(np.zeros((32, 32), dtype=np.float32), vector, 1024)[0] == (32, 32)
    assert key(vector.astype(np.float16), vector, 1024) != key(vector, vector, 1024)
    assert key(vector, vector, 2048) != key(vector, vector, 1024)
    # NumPy scalars are part of the key by their value, also when passed by name
    assert kernel._tuning_key((vector, vector), {"n": np.int32(7)}, _Launch())[1] == 7


def test_key_must_name_kernel_arguments():
    """The names in key are checked when the decorator is applied, key cannot be a function."""

    def decorate(key):
        return autotune({"x": [1]}, key=key, call_function=_recording_call_function)(_plain_vector_kernel)

    with pytest.raises(ValueError, match="'N'"):
        decorate(["N"])
    with pytest.raises(ValueError, match="tunable parameters"):
        decorate(["x"])
    with pytest.raises(TypeError):
        decorate(lambda c, a, n: n)
    with pytest.raises(TypeError):
        decorate("n")


def test_autotune_needs_call_function_for_unknown_dsls():
    with pytest.raises(ValueError, match="call_function"):
        autotune({"x": [1]})(_plain_kernel)
    kernel = autotune({"x": [1]}, call_function=_recording_call_function)(_plain_kernel)
    assert kernel.dsl is None


def test_autotune_needs_tune_params_or_configs():
    with pytest.raises(ValueError):
        autotune()
    with pytest.raises(ValueError):
        autotune({"x": [1]}, configs=[{"x": 1}])


def test_wisdom_files(tmp_path):
    filename = wisdom.wisdom_file(tmp_path, "vector_add")
    params = ["block_size_x", "num_warps"]
    results = [{"block_size_x": 128, "num_warps": 4, "time": 2.0}, {"block_size_x": 256, "num_warps": 4, "time": 1.0}]
    key = (4096, "torch.float32")
    wisdom.write_wisdom(filename, "vector_add", params, key, "GPU A", results)
    wisdom.write_wisdom(filename, "vector_add", params, key, "GPU B", results[:1])

    # the file follows the format of Kernel Launcher
    with open(filename) as handle:
        lines = [json.loads(line) for line in handle]
    assert lines[0] == {"tunable_parameters": params, "version": "1.0", "objective": "time", "key": "vector_add"}
    assert lines[1]["config"] == [128, 4]
    assert lines[1]["problem_size"] == [4096]
    assert lines[1]["environment"] == {"device_name": "GPU A"}

    records = wisdom.read_wisdom(filename, params)
    assert len(records) == 3
    assert wisdom.best_wisdom_config(records, key, "GPU A", params) == {"block_size_x": 256, "num_warps": 4}
    assert wisdom.best_wisdom_config(records, key, "GPU B", params) == {"block_size_x": 128, "num_warps": 4}
    assert wisdom.best_wisdom_config(records, key, "GPU C", params) is None
    assert wisdom.best_wisdom_config(records, (8192, "torch.float32"), "GPU A", params) is None

    # results for the same key and GPU are replaced, others are kept
    wisdom.write_wisdom(filename, "vector_add", params, key, "GPU A", [dict(results[0], time=0.5)])
    records = wisdom.read_wisdom(filename, params)
    assert len(records) == 2
    assert wisdom.best_wisdom_config(records, key, "GPU A", params) == {"block_size_x": 128, "num_warps": 4}

    # records are selected by the objective, records without the objective are not used
    scores = [dict(results[0], score=3.0), dict(results[1], score=5.0)]
    wisdom.write_wisdom(filename, "vector_add", params, key, "GPU C", scores, objective="score")
    records = wisdom.read_wisdom(filename, params)
    assert wisdom.best_wisdom_config(records, key, "GPU C", params, "score", True) == {"block_size_x": 256, "num_warps": 4}
    assert wisdom.best_wisdom_config(records, key, "GPU C", params, "score") == {"block_size_x": 128, "num_warps": 4}
    assert wisdom.best_wisdom_config(records, key, "GPU A", params, "score", True) is None

    # a file of a kernel with other tunable parameters is neither used nor overwritten
    assert wisdom.read_wisdom(filename, ["block_size_x"]) == []
    wisdom.write_wisdom(filename, "vector_add", ["block_size_x"], key, "GPU A", [{"block_size_x": 64, "time": 1.0}])
    assert len(wisdom.read_wisdom(filename, params)) == 4


@pytest.mark.parametrize(
    "import_statement, decorator",
    [
        ("from kernel_tuner import autotune", "autotune"),
        ("import kernel_tuner", "kernel_tuner.autotune"),
        ("import kernel_tuner as kt", "kt.autotune"),
        ("from kernel_tuner.decorator import autotune", "autotune"),
        ("import kernel_tuner.decorator as ktd", "ktd.autotune"),
    ],
)
def test_kernel_copies_drop_autotune_decorator(tmp_path, import_statement, decorator):
    """The modules created for each configuration contain the kernel without the autotune decorator."""
    source = tmp_path / "kernel.py"
    source.write_text(
        "import functools\n"
        f"{import_statement}\n"
        "\n"
        f"@{decorator}(tune_params={{'x': [1, 2]}})\n"
        "@functools.lru_cache\n"
        "def kernel(a):\n"
        "    return a * x\n"
    )
    kernel_source = KernelSourceFn("kernel", str(source), "generic_python", call_function=lambda f, args, kwargs: None)
    # only the other decorators are kept, x is replaced by the value of the tunable parameter
    assert len(kernel_source.source_tree.decorator_list) == 1
    kernel_function, _ = kernel_source.apply_params_to_source_fn({"x": 3})
    assert not isinstance(kernel_function, AutotunedKernel)
    assert kernel_function(2) == 6


# tests that tune kernels on a GPU ------------------------------------------------------------------------------


@pytest.mark.parametrize("dsl", dsls)
def test_autotune_dsl(dsl):
    """The kernel is tuned when it is launched with a new tuning key, and the best configuration is launched."""
    module = kernel_module(dsl)
    kernel = fresh_kernel(module)
    num_configs = len([config for config in _product(kernel.tune_params)])

    launch_and_check(module, kernel, 5000)
    assert len(kernel.tuning_results) == 1
    assert len(next(iter(kernel.tuning_results.values()))) == num_configs

    # the same key is not tuned again, a new key is
    launch_and_check(module, kernel, 5000)
    assert len(kernel.tuning_results) == 1
    launch_and_check(module, kernel, 7000)
    assert len(kernel.tuning_results) == 2
    for params in kernel.best_configs.values():
        assert all(params[name] in values for name, values in kernel.tune_params.items())


@pytest.mark.parametrize("dsl", [dsl for dsl in dsls if dsl.values[0] in ("warp", "cutile")])
def test_autotune_triton_style_launch(dsl):
    """cuTile and Warp kernels can also be launched like Triton kernels, besides with launch()."""
    module = kernel_module(dsl)
    kernel = fresh_kernel(module)
    launch_and_check(module, kernel, 5000, launch=module.launch_subscript)
    launch_and_check(module, kernel, 5000)
    assert len(kernel.tuning_results) == 1


@pytest.mark.parametrize("dsl", dsls)
def test_autotune_parallel_compile(dsl, monkeypatch):
    """Kernels are compiled in parallel while tuning, in worker processes for the DSLs that need these."""
    from kernel_tuner.backends.generic_python_processes import PROCESS_BUILD_DSLS, BuildProcessPool

    built = []
    original_build = BuildProcessPool.build

    def recording_build(self, *args, **kwargs):
        built.append(original_build(self, *args, **kwargs))
        return built[-1]

    monkeypatch.setattr(BuildProcessPool, "build", recording_build)
    module = kernel_module(dsl)
    kernel = fresh_kernel(module, parallel_compile=2)
    launch_and_check(module, kernel, 5000)
    assert len(next(iter(kernel.tuning_results.values()))) == len(list(_product(kernel.tune_params)))

    # the call function can be sent to worker processes, unless the launch dimensions are lambdas (Numba here)
    if dsl in PROCESS_BUILD_DSLS and dsl != "numba":
        assert built and all(built)


def _product(tune_params):
    import itertools

    return itertools.product(*tune_params.values())


@skip_if_no_torch
@skip_if_no_triton
def test_autotune_wisdom(tmp_path, monkeypatch):
    """Tuning results are stored in a wisdom file, which a new kernel object uses instead of tuning again."""
    module = kernel_module("triton")
    kernel = fresh_kernel(module, wisdom=tmp_path)
    launch_and_check(module, kernel, 5000)
    filename = wisdom.wisdom_file(tmp_path, "vector_add")
    records = wisdom.read_wisdom(filename, list(kernel.tune_params))
    assert len(records) == 4
    assert all(record["problem_size"] == [5000] for record in records)

    def no_tuning(*args, **kwargs):
        raise AssertionError("the kernel is tuned although the wisdom file has results")

    new_kernel = fresh_kernel(module, wisdom=tmp_path)
    monkeypatch.setattr(new_kernel, "_tune", no_tuning)
    launch_and_check(module, new_kernel, 5000)
    assert new_kernel.best_configs == kernel.best_configs


@skip_if_no_torch
def test_autotune_wisdom_shapes(tmp_path, monkeypatch):
    """Arrays of different shapes in key are tuned separately, and stored as separate keys in the wisdom file."""
    import torch

    module = kernel_module("torch")
    options = {**module.AUTOTUNE, "key": ["c"], "wisdom": tmp_path}
    kernel = autotune(**options)(module.scale.kernel)

    def launch(kernel, n):
        a = torch.randn(n, device="cuda")
        c = torch.zeros_like(a)
        kernel(c, a, n)
        torch.cuda.synchronize()
        assert torch.allclose(c, 3 * a)

    for n, tuning_runs in ((1000, 1), (2000, 2), (1000, 2)):
        launch(kernel, n)
        assert len(kernel.tuning_results) == tuning_runs
    assert [key[0] for key in kernel.best_configs] == [(1000,), (2000,)]

    records = wisdom.read_wisdom(wisdom.wisdom_file(tmp_path, "scale"), list(kernel.tune_params))
    assert sorted({(tuple(record["key"][0]), tuple(record["problem_size"])) for record in records}) == [
        ((1000,), (1000,)),
        ((2000,), (2000,)),
    ]
    assert len(records) == 2 * len(kernel.tune_params["factor"])

    # a new kernel object launches both shapes with the configurations in the wisdom file
    def no_tuning(*args, **kwargs):
        raise AssertionError("the kernel is tuned although the wisdom file has results")

    new_kernel = autotune(**options)(module.scale.kernel)
    monkeypatch.setattr(new_kernel, "_tune", no_tuning)
    launch(new_kernel, 1000)
    launch(new_kernel, 2000)
    assert new_kernel.best_configs == kernel.best_configs


_call_devices = []


def _call_recording_device(kernel_function, args, kwargs, grid, threads, params, launch=None):
    _call_devices.append(args[0].device)
    return kernel_function(*args, **kwargs)


@skip_if_no_torch
def test_autotune_current_device():
    """The kernel is tuned and launched on the current device, which is still current afterwards."""
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    module = kernel_module("torch")
    kernel = autotune(**{**module.AUTOTUNE, "call_function": _call_recording_device})(module.scale.kernel)
    previous = torch.cuda.current_device()
    try:
        torch.cuda.set_device(1)
        a = torch.randn(1000, device="cuda")
        c = torch.zeros_like(a)
        _call_devices.clear()
        kernel(c, a, 1000)
        torch.cuda.synchronize()
        assert torch.allclose(c, 3 * a)
        # the copies of the arguments that are tuned, and the arguments of the user, are on device 1
        assert len(_call_devices) > 3
        assert set(_call_devices) == {torch.device("cuda", 1)}
        assert torch.cuda.current_device() == 1
    finally:
        torch.cuda.set_device(previous)


@skip_if_no_torch
@skip_if_no_triton
def test_autotune_triton_configs():
    """A list of triton.Config objects can be used instead of tune_params, only these are benchmarked."""
    import triton

    module = kernel_module("triton")
    configs = [triton.Config({"block_size_x": 128}, num_warps=2), triton.Config({"block_size_x": 256}, num_warps=8)]
    kernel = autotune(configs=configs, key=["n"])(module.vector_add.kernel)
    launch_and_check(module, kernel, 5000)
    results = next(iter(kernel.tuning_results.values()))
    assert sorted((r["block_size_x"], r["num_warps"]) for r in results) == [(128, 2), (256, 8)]


@skip_if_no_torch
@skip_if_no_triton
def test_autotune_reference():
    """The outputs are verified with the reference function, wrong outputs stop tuning with an error."""
    module = kernel_module("triton")
    kernel = fresh_kernel(module, reference=lambda c, a, b, n: {"c_ptr": a + b}, atol=1e-5)
    launch_and_check(module, kernel, 5000)

    wrong = fresh_kernel(module, reference=lambda c, a, b, n: [a - b], atol=1e-5)
    with pytest.raises(RuntimeError, match="verification failed"):
        launch_and_check(module, wrong, 5000)


@skip_if_no_torch
@skip_if_no_numba_cuda
def test_autotune_reference_numpy():
    """Expected outputs computed with NumPy from the arrays of another DSL are compared with the outputs."""
    module = kernel_module("numba")
    kernel = fresh_kernel(module, reference=lambda c, a, b, n: {"c": a.copy_to_host() + b.copy_to_host()})
    launch_and_check(module, kernel, 5000)


@skip_if_no_torch
@skip_if_no_triton
def test_autotune_keyword_arguments():
    """Kernel arguments can be passed by name, also while tuning."""
    import torch
    import triton

    module = kernel_module("triton")
    kernel = fresh_kernel(module)
    c, a, b = vectors(5000)
    kernel[lambda meta: (triton.cdiv(meta["n"], meta["block_size_x"]),)](c, a, b_ptr=b, n=5000)
    torch.cuda.synchronize()
    assert torch.allclose(c, a + b)


@skip_if_no_torch
def test_autotune_call_function_and_objective():
    """Kernels without a supported DSL are launched by the call function, the objective selects the best."""
    import torch

    module = kernel_module("torch")
    # options that the decorator passes to tune_kernel itself can be None, the default of tune_kernel
    kernel = autotune(**module.AUTOTUNE, lang=None, answer=None, problem_size=None)(module.scale.kernel)
    a = torch.randn(4096, device="cuda")
    c = torch.zeros_like(a)

    module.launches.clear()
    with warnings.catch_warnings():
        # Kernel Tuner does not warn that no tunable parameter sets the thread block dimensions
        warnings.filterwarnings("error", category=UserWarning, module=r"kernel_tuner\.")
        kernel(c, a, 4096)
    torch.cuda.synchronize()
    assert list(kernel.best_configs.values()) == [{"factor": 3.0}]
    assert torch.allclose(c, 3 * a)
    # the call function launches the kernel while tuning and the best configuration, with the user's launch
    assert len(module.launches) > 3
    assert all(launch == (None, None, {}) for launch in module.launches)

    kernel[(16,)](c, a, 4096)
    assert module.launches[-1] == ((16,), None, {})
    assert len(kernel.tuning_results) == 1
