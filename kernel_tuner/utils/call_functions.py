"""Default call functions that launch kernels written in Python DSLs, used with ``lang="generic_python"``.

A call function receives the kernel function with the tunable parameters of the current configuration
inserted, the kernel arguments as prepared by Kernel Tuner (PyTorch CUDA tensors and Python scalars),
and keyword arguments for the tunable parameters that are also arguments of the kernel. Optionally, it
also receives the grid and thread block dimensions computed by Kernel Tuner, the tunable parameters
of the configuration, and the launch options, see :func:`kernel_tuner.util.normalize_call_function`.

When ``call_function`` is not passed to ``tune_kernel`` or ``run_kernel``, the DSL of the kernel is
detected and the matching call function from this module is used. The :func:`kernel_tuner.autotune`
decorator uses the same call functions, both to tune the kernel and to launch the best configuration.

``launch`` is None when the kernel is launched by ``tune_kernel``. When the kernel is launched by the
``autotune`` decorator, ``launch`` is a dictionary with the options of the launch syntax of the DSL that the
user launched the kernel with, such as a stream, and the grid and thread block dimensions are those of that
launch (which are None when the launch has none). The options per DSL are:

- Numba: ``stream`` and ``sharedmem``, as in ``kernel[grid, block, stream, sharedmem]``
- CuPy: the keyword arguments of the kernel call, such as ``shared_mem`` and ``stream``
- Warp: the keyword arguments of ``wp.launch``, the grid is the ``dim`` argument of ``wp.launch``
- TileLang: ``factory_args`` and ``factory_kwargs``, the arguments of the kernel factory
- cuTile: ``stream``

The DSLs are optional dependencies, so they are only imported when a call function is used.
"""

import math
import weakref

# launch options of Triton that can be tunable parameters
TRITON_LAUNCH_OPTIONS = ("num_warps", "num_stages", "num_ctas", "maxnreg")


def _convert_tensors(args, convert):
    """Convert the PyTorch tensors in args using convert, leave other arguments as they are."""
    import torch

    return [convert(arg) if isinstance(arg, torch.Tensor) else arg for arg in args]


def call_triton(kernel_function, args, kwargs, grid, threads, params, launch=None):
    """Launch a Triton kernel, the launch options in TRITON_LAUNCH_OPTIONS are taken from the tunable parameters."""
    options = {option: params[option] for option in TRITON_LAUNCH_OPTIONS if option in params}
    return kernel_function[grid](*args, **kwargs, **options)


def call_numba(kernel_function, args, kwargs, grid, threads, launch=None):
    """Launch a Numba CUDA kernel, launch can contain the stream and the dynamic shared memory size."""
    from numba import cuda

    launch = launch or {}
    numba_args = _convert_tensors(args, cuda.as_cuda_array)
    config = (grid, threads, launch.get("stream", 0), launch.get("sharedmem", 0))
    return kernel_function[config](*numba_args, **kwargs)


def call_cupyx(kernel_function, args, kwargs, grid, threads, launch=None):
    """Launch a CuPy JIT (cupyx.jit.rawkernel) kernel, which only accepts positional arguments."""
    import cupy as cp

    cupy_args = _convert_tensors(args, cp.from_dlpack)
    return kernel_function(grid, threads, (*cupy_args, *kwargs.values()), **(launch or {}))


def call_warp(kernel_function, args, kwargs, grid, threads, params, launch=None):
    """Launch a Warp kernel.

    The launch dimensions are taken from the tunable parameter ``dim`` if present, also when the kernel is launched
    by the autotune decorator, like a problem size that is set by a tunable parameter. Otherwise, when the kernel is
    launched by the autotune decorator, the grid is the ``dim`` of the user's launch, and when it is launched by
    tune_kernel, the total number of threads is used. The thread block size is taken from the tunable parameter
    ``block_dim`` if present, otherwise from the thread block dimensions, if any.
    """
    import warp as wp

    wp.init()
    options = dict(launch or {})
    if "dim" in params:
        dim = params["dim"]
    elif launch is not None:
        dim = grid
    else:
        # launch with as many dimensions as the problem, kernels using i = wp.tid() need a 1D launch
        dim = [g * t for g, t in zip(grid, threads)]
        while len(dim) > 1 and dim[-1] == 1:
            dim.pop()
    if "block_dim" in params:
        options["block_dim"] = params["block_dim"]
    elif threads is not None:
        options["block_dim"] = math.prod(threads) if isinstance(threads, (tuple, list)) else threads
    warp_args = _convert_tensors(args, wp.from_torch)
    return wp.launch(kernel_function, dim=dim, inputs=[*warp_args, *kwargs.values()], **options)


def call_taichi(kernel_function, args, kwargs):
    """Launch a Taichi kernel, Taichi determines the launch configuration itself."""
    return kernel_function(*args, **kwargs)


# CuTe kernels compiled per kernel function, these are kept as long as the kernel function exists
_compiled_cute_kernels = weakref.WeakKeyDictionary()


def call_cute(kernel_function, args, kwargs):
    """Compile and launch a CuTe DSL kernel, the kernel is compiled once per kernel function."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    cute_args = _convert_tensors(args, from_dlpack)
    compiled_kernel = _compiled_cute_kernels.get(kernel_function)
    if compiled_kernel is None:
        compiled_kernel = _compiled_cute_kernels[kernel_function] = cute.compile(kernel_function, *cute_args)
    return compiled_kernel(*cute_args, **kwargs)


def call_tilus(kernel_function, args, kwargs):
    """Launch a Tilus kernel, Tilus kernels are scripts that determine the launch configuration themselves."""
    return kernel_function(*args, **kwargs)


def call_tilelang(kernel_function, args, kwargs, launch=None):
    """Launch a TileLang kernel, the tunable parameters are passed to the kernel factory function.

    When the kernel is launched by the autotune decorator, the factory is called with the factory arguments of
    the user's launch. TileLang caches the kernels that the factory returns.
    """
    launch = launch or {}
    factory_kwargs = {**launch.get("factory_kwargs", {}), **kwargs}
    compiled_kernel = kernel_function(*launch.get("factory_args", ()), **factory_kwargs)
    return compiled_kernel(*args)


def call_cutile(kernel_function, args, kwargs, grid, launch=None):
    """Launch a cuTile kernel on the stream in launch, or on the current PyTorch stream.

    ``ct.launch`` only accepts positional arguments, so the tunable parameters that are also kernel
    arguments are passed after the other arguments: these should be the last arguments of the kernel.
    Large tiles can take very long to compile, so the compile time is limited to 60 seconds, the
    resulting timeout error makes Kernel Tuner skip the configuration.
    """
    import cuda.tile as ct
    import torch

    stream = (launch or {}).get("stream") or torch.cuda.current_stream()
    with ct.compiler_timeout(60):
        return ct.launch(stream, grid, kernel_function, (*args, *kwargs.values()))


DEFAULT_CALL_FUNCTIONS = {
    "triton": call_triton,
    "numba": call_numba,
    "cupyx": call_cupyx,
    "warp": call_warp,
    "taichi": call_taichi,
    "cute": call_cute,
    "tilus": call_tilus,
    "tilelang": call_tilelang,
    "cutile": call_cutile,
}


def get_default_call_function(dsl):
    """Return the default call function for a DSL, as detected by detect_python_dsl."""
    if dsl not in DEFAULT_CALL_FUNCTIONS:
        raise ValueError(f"No default call function for DSL {dsl}, supported are {list(DEFAULT_CALL_FUNCTIONS)}")
    return DEFAULT_CALL_FUNCTIONS[dsl]
