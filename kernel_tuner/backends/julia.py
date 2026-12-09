"""Kernel Tuner backend for running Julia GPU kernels (KernelAbstractions.jl) via JuliaCall.

This backend allows Julia kernels to be compiled, launched, and observed from Python using Kernel Tuner.

Requirements:
  pip install juliacall
  and in Julia: ] add CUDACore NVML / AMDGPU / oneAPI / Metal (will be automatically installed if not present)
  An installed CUDA.jl is used as is, as it contains CUDACore and NVML.
  The GPUs are detected with GPUDiscovery.jl (installed if not present), which also lets the user choose the platform,
  see `chosen_julia_backend`.
  When installing CUDACore, a compatible local CUDA toolkit is used if available instead of downloading one,
  see `KERNEL_TUNER_JULIA_LOCAL_CUDA_TOOLKIT` in julia_helper.py.
  Likewise, AMDGPU.jl uses a local ROCm if available instead of the one it downloads (from version 2.12), see
  `KERNEL_TUNER_JULIA_LOCAL_ROCM` in julia_helper.py. The downloaded ROCm fails to start ("no device found") when the
  libraries of another ROCm are loaded too, usually through `LD_LIBRARY_PATH` set by a ROCm module: use the local ROCm,
  or unset `LD_LIBRARY_PATH` before starting Python.

Notes:
- The kernel string should contain a valid Julia GPU kernel function definition.
- The kernel name must match the Julia function to be launched.
- Array arguments (NumPy arrays, or Julia arrays on the host or a device) are copied to the array type of the backend
  (CuArray, ROCArray, oneArray or MtlArray, or Array on the CPU); scalars and other values are passed as they are,
  except that Python floats become Float32 (pass a np.float64 for a Float64).
  Constant and texture memory are not implemented.
"""

import os
import sys
import uuid
from pathlib import Path
from warnings import warn
from dataclasses import dataclass
from typing import Optional
from time import perf_counter

import numpy as np

# Julia stops its threads for garbage collection by letting them access a protected memory page, and handles the
# resulting signal itself, but only if JuliaCall lets Julia install its signal handlers. GPU packages run Julia code on
# threads of their own (e.g. Metal.jl waits for the GPU on GPUToolbox worker threads), even if Julia was started with a
# single thread, so without this a garbage collection can crash Python with a bus error or segmentation fault.
# JuliaCall reads this setting when it is first imported, so it is set here, before any import of JuliaCall.
# This also lets Julia take over Ctrl-C, which the backend hands back to Python (see `give_interrupts_to_python`).
JULIACALL_HANDLE_SIGNALS = "PYTHON_JULIACALL_HANDLE_SIGNALS"
if "juliacall" not in sys.modules:
    os.environ.setdefault(JULIACALL_HANDLE_SIGNALS, "yes")



def give_interrupts_to_python(jl):
    """Let Ctrl-C raise a KeyboardInterrupt in Python again, after JuliaCall started Julia with signal handling.

    Julia only needs its own signal handlers for garbage collection (SIGSEGV / SIGBUS), but it also takes over the
    interrupt signal (SIGINT), so that Ctrl-C would not stop tuning. Python's handler is installed again, so that Ctrl-C
    raises a KeyboardInterrupt once the current call into Julia returns. Julia is told not to exit on Ctrl-C, in case
    its handler is still in place (Python can only install signal handlers from the main thread).
    """
    import signal
    import threading

    jl.seval("Base.exit_on_sigint(false)")
    if threading.current_thread() is threading.main_thread():
        handler = signal.getsignal(signal.SIGINT)  # Python's handler (e.g. that of a Jupyter kernel), overridden by Julia
        if handler is not None:
            signal.signal(signal.SIGINT, handler)


from kernel_tuner.backends.backend import GPUBackend
from kernel_tuner.observers.julia import JuliaRuntimeObserver
from kernel_tuner.util import SkippableFailure

from .julia_helper import (
    GPUDISCOVERY,
    PREFERENCE_PACKAGES,
    backend_map,
    local_cuda_toolkit_preferences,
    local_rocm_preferences,
)


jl = None
JuliaError = None
# The Julia module with the helper functions of the backend in use (see `julia_helper.jl`), one per backend. These are
# anonymous modules: they are not bound to a name in Julia's `Main`, so nothing is defined in the user's session.
helper = None
helper_modules = {}


def new_julia_module(name, code):
    """Evaluate ``code`` in a new anonymous Julia module called ``name`` and return the module.

    The module is not bound in ``Main``: it lives as long as Python (or a Julia function defined in it) refers to it.
    """
    define = jl.seval("""
        function (name, code)
            m = Module(Symbol(name))
            # as in a module defined with `module`, which a module created like this does not get in every Julia version
            isdefined(m, :include) || Core.eval(m, :(include(path::AbstractString) = Base.include($m, path)))
            isdefined(m, :eval) || Core.eval(m, :(eval(x) = Core.eval($m, x)))
            Base.include_string(m, code, string(name))
            return m
        end
        """)
    return define(name, code)


def start_julia():
    """Start Julia through JuliaCall (if not yet started) and return its Main module."""
    global jl, JuliaError
    if jl is None:
        # imported here, so that Julia is only started (and e.g. its CUDA driver loaded) when the backend is used
        # (when Julia runs Python instead, e.g. from KernelTuner.jl, JuliaCall did not start Julia and Julia handles signals)
        juliacall_config = getattr(sys.modules.get("juliacall"), "CONFIG", {})
        if juliacall_config.get("inited") and juliacall_config.get("opt_handle_signals") != "yes":
            warn(
                "JuliaCall started Julia without signal handling, "
                "which can crash Python with a bus error or segmentation fault during garbage collection. "
                f"Set the environment variable {JULIACALL_HANDLE_SIGNALS}=yes before JuliaCall is first imported."
            )
        try:
            from juliacall import JuliaError as julia_error
            from juliacall import Main as julia_main
        except ImportError as e:
            raise ImportError("JuliaCall not installed. Please run `pip install juliacall`.") from e
        jl, JuliaError = julia_main, julia_error
    if getattr(sys.modules.get("juliacall"), "CONFIG", {}).get("opt_handle_signals") == "yes":
        give_interrupts_to_python(jl)
    return jl


GPUDISCOVERY_PKGID = f'Base.PkgId(Base.UUID("{GPUDISCOVERY["uuid"]}"), "{GPUDISCOVERY["name"]}")'


def julia_is_host():
    """Whether Julia runs Python (e.g. KernelTuner.jl, through PythonCall), instead of JuliaCall running Julia.

    Julia packages are then installed in the active Julia environment with Pkg, as juliapkg (which manages the Julia
    environment of JuliaCall) is not used. Call after ``start_julia``.
    """
    return not getattr(sys.modules.get("juliacall"), "CONFIG", {}).get("inited", False)


def gpudiscovery():
    """Return GPUDiscovery.jl, which detects the GPUs, loaded in Julia (and installed with juliapkg if needed).

    It is loaded by its UUID, so that it is also found when it is a dependency of a package in the active environment
    instead of in the environment itself, as with KernelTuner.jl. Loading it loads no GPU package.
    """
    jl = start_julia()
    pkgid = GPUDISCOVERY_PKGID
    if not jl.seval(f"haskey(Base.loaded_modules, {pkgid}) || Base.locate_package({pkgid}) !== nothing"):
        warn(f"{GPUDISCOVERY['name']} not found, attempting to install it directly.")
        if julia_is_host():
            jl.seval(f'import Pkg; Pkg.add(name="{GPUDISCOVERY["name"]}", version="{GPUDISCOVERY["version"]}")')
        else:
            import juliapkg

            juliapkg.add(GPUDISCOVERY["name"], GPUDISCOVERY["uuid"], version=GPUDISCOVERY["version"])
            juliapkg.resolve()
    return jl.seval(f"Base.require({pkgid})")


def julia_backend(platform):
    """Return the backend name of a GPUDiscovery.jl platform, its platform name (e.g. "cuda"), a key of ``backend_map``."""
    return str(gpudiscovery().platform_key(platform))


def detect_julia_gpu_backends():
    """Detect the Julia backends available on this machine with GPUDiscovery.jl, without loading any GPU package.

    Returns the backends of the GPUs that the operating system reports, followed by "cpu", which is always available.
    The backends are named as the GPUDiscovery.jl platforms: "cuda", "rocm", "oneapi", "metal" and "cpu".
    Intel GPUs are only reported if there is no other GPU, as they are usually integrated GPUs next to a discrete one.
    """
    return [julia_backend(platform) for platform in gpudiscovery().detect_all()] + ["cpu"]


def chosen_julia_backend():
    """Return the backend of the platform chosen with GPUDiscovery.jl, or None if none was chosen.

    A platform is chosen with the environment variable ``GPUDISCOVERY_PLATFORM`` (e.g. "cuda", "amd", "intel", "metal"
    or "cpu"), or saved in the Julia environment with ``GPUDiscovery.set_platform!``.
    """
    platform = gpudiscovery().chosen_platform()
    return None if platform is None else julia_backend(platform)


def julia_backend_name(name):
    """Return the backend name for a name given by the user: a GPUDiscovery.jl platform name or alias.

    The names are case insensitive. Besides the backend names ("cuda", "rocm", "oneapi", "metal" and "cpu"), the
    GPUDiscovery.jl aliases include e.g. "nvidia", "amd", "hip", "intel" and "apple".
    """
    if name.lower() in backend_map:
        return name.lower()
    try:
        return julia_backend(gpudiscovery().platform(name))
    except JuliaError as e:
        raise ValueError(
            f"Unknown Julia backend '{name}', choose from {', '.join(backend_map)} or a GPUDiscovery.jl platform name."
        ) from e


def to_numpy(array, dtype=None):
    """Return a NumPy copy of a Julia array (on the host or a device), of ``dtype`` if given.

    NumPy has no dtype for some Julia element types, such as BFloat16, and would convert those element by element into
    Python objects. Such arrays are converted in Julia instead, to ``dtype`` or by default to float32.
    """
    dtype = None if dtype is None else np.dtype(dtype).name
    return np.asarray(helper.host_array(array, dtype))


def zeros_like(array):
    """Return NumPy zeros with the shape of a Julia array and its NumPy dtype (float32 if NumPy has none, see ``to_numpy``)."""
    return np.zeros(tuple(int(n) for n in jl.size(array)), dtype=str(helper.numpy_dtype(array)), order="F")


@dataclass(frozen=True)
class JuliaKernel:
    """Immutable Julia kernel representation, particularly useful for caching and parallel tuning."""
    function: object
    params: tuple
    ndrange: Optional[tuple] = None  # the number of work items, see `run_kernel`


class JuliaFunctions(GPUBackend):
    """Backend for running Julia kernels (CUDA.jl) through JuliaCall."""

    units = {"time": "ms"}
    last_selected_device = None

    def __init__(self, device=0, iterations=7, compiler_options=None, observers=None):
        """Initialize Julia backend using JuliaCall."""
        start_julia()

        # process passed options and backends
        self.process_compiler_options(compiler_options)
        self.available_backends = detect_julia_gpu_backends()
        backend_name = self.verify_backends_with_options(compiler_options)

        # Initialize backend attributes
        self.device = device
        self.iterations = iterations
        self.compiler_options = compiler_options or []
        self.allocations = []
        self.current_kernel = None
        self.smem_size = 0

        # Event tracking for async kernel launches
        self._start_event = None
        self._end_event = None

        # Initialize Julia backend
        self.backend = None
        self.start_evt = None
        self.end_evt = None
        self.launch_kernel_time = None
        self.launch_kernel_time_start = None
        self.initialize_backend(device, backend_name=backend_name)

        # set device environment info
        self.env = {
            "device_name": self.name,
            "compute_capability": self.cc,
            "iterations": iterations,
            "compiler_options": self.compiler_options,
            "uuid": self.uuid,
            "pci_bus_id": self.pci_bus_id,
        }
        # PCI domain and device ID are only known for some backends (AMD), only add them when available
        if self.pci_domain_id is not None:
            self.env["pci_domain_id"] = self.pci_domain_id
        if self.pci_device_id is not None:
            self.env["pci_device_id"] = self.pci_device_id

        # setup observers
        self.observers = observers or []
        self.observers.append(
            # TODO this single stateful default observer currently prevents parallel tuning
            JuliaRuntimeObserver(
                jl.Main.KernelAbstractions,
                self,
                self.backend,
                self.backend_mod,
                self.backend_name,
                stream=self.stream,
                start_event=self.start_evt,
                end_event=self.end_evt,
            )
        )
        for observer in self.observers:
            observer.register_device(self)

        # setup the Julia module for kernel launch, once per backend
        global helper
        if self.backend_name not in helper_modules:
            helper_dir = Path(__file__).parent
            code = f"""
                using KernelAbstractions
                {self.backend_using}
                const kt_julia_backend = {self.ka_backend}()
                const arraytype = {self.arraytype}
                include(raw"{helper_dir / "julia_helper.jl"}")
                """
            if self.backend_name != "cpu":
                code += f'include(raw"{helper_dir / f"julia_helper_ext_{self.backend_name}.jl"}")\n'
            helper_modules[self.backend_name] = new_julia_module("KernelTunerHelper", code)
        helper = helper_modules[self.backend_name]

        self.kernel_modules = {}  # the Julia module of each kernel source, see `compile`
        self.launch_kernel = helper.launch_kernel
        self.synchronize_gpu = helper.synchronize_gpu
        self.to_gpuarray = helper.to_gpuarray

        # Metal specific functions
        self.use_metal_buffer = self.backend_name == "metal"
        if self.use_metal_buffer:
            self.metal_kernel_finished = helper.metal_kernel_finished
            self.metal_gpu_time_ms = helper.metal_gpu_time_ms

    def initialize_backend(self, device, backend_name):
        """Initialize the Julia backend ``backend_name``: 'cuda', 'rocm', 'oneapi', 'metal' or 'cpu'."""
        backend_name = backend_name.lower()
        if backend_name not in backend_map:
            raise ValueError(f"Unknown backend: {backend_name}")
        info = backend_map[backend_name]
        self.backend_name = backend_name
        backend_pkg = info["package"]

        if backend_pkg is not None:
            # Ensure the package is installed
            packages = [backend_pkg] + info.get("extra_packages", [])
            preferences = None
            if backend_name == "cuda":
                if self.package_installed("CUDA"):
                    # CUDA.jl contains CUDACore and NVML, use it as is (see julia_load_cuda.jl)
                    packages = []
                elif not self.package_installed(backend_pkg):
                    # CUDA.jl downloads a CUDA toolkit on installation, prefer a compatible local toolkit instead
                    preferences = local_cuda_toolkit_preferences()
            elif backend_name == "rocm":
                # AMDGPU.jl downloads ROCm, prefer a local ROCm instead; it reads the preference when it is loaded
                preferences = local_rocm_preferences()
            allow_install = backend_name != "oneapi"  # avoid Intel false positives
            if julia_is_host():
                installed = self.install_platform_package(backend_name, packages, allow_install)
            else:
                installed = self.check_package_and_install(packages, allow_install, preferences=preferences)
            if not installed:
                if self.backend_requested:
                    raise ImportError(f"Julia backend {backend_name} requested, but {backend_pkg} is not installed.")
                warn(f"Julia backend {backend_name} detected, but {backend_pkg} is not installed. Using the CPU backend.")
                return self.initialize_backend(device, "cpu")

            # # Set debug level if needed
            # if backend_name == "cuda":
            #     jl.seval("ENV[\"JULIA_CUDA_DEBUG\"] = \"2\"")

        # Bring module into Python
        self.backend_mod_name = info["module"]
        self.ka_backend = info["ka_backend"]
        # jl.seval(f"using KernelAbstractions, {info['module']}")
        # KernelAbstractions is a dependency of the backend packages, but must be a direct dependency to be loaded
        self.check_package_and_install("KernelAbstractions")
        jl.seval("using KernelAbstractions")
        # the statement that loads the backend package in a module (the helper module and the modules of the kernels)
        self.backend_using = ""
        if backend_pkg is not None:
            if info.get("loader") is not None:
                # the loader binds the module in Main, other modules use that binding
                jl.include(str(Path(__file__).parent / info["loader"]))
                jl.seval(f"using .{info['module']}")
                self.backend_using = f"const {info['module']} = Main.{info['module']}; using .{info['module']}"
            else:
                jl.seval(f"using {info['module']}")
                self.backend_using = f"using {info['module']}"
        backend_mod = getattr(jl.Main, self.backend_mod_name)
        self.backend_mod = backend_mod
        # the backend of a temporary array, in a `let` block so that no global is left behind in Main
        self.backend = jl.seval(f"let a = {info['arraytype']}(zeros(Float32, 2)); KernelAbstractions.get_backend(a); end")
        self.arraytype = info["arraytype"]

        # Select device
        try:
            if int(device) == 0 and backend_name != "cuda":
                # Julia uses 1-based indexing, but the CUDA backend uses 0-based so we skip that
                device = 1
            jl.seval(info["device_select"](int(device)))
            self.last_selected_device = device
        except Exception as e:
            raise RuntimeError(f"Failed to select Julia {info['module']} device {device}: {e}") from e

        # Query device name
        try:
            self.name = str(jl.seval(info["name"]))
        except JuliaError:
            self.name = f"{backend_name}-device-{device}"

        # Query capability if available
        if info["capability"] is not None:
            try:
                cc_tuple = jl.seval(info["capability"])
                # CUDA returns structs with major/minor fields
                self.cc = f"{cc_tuple.major}{cc_tuple.minor}"
                self.capability = f"{cc_tuple.major}.{cc_tuple.minor}"
            except JuliaError:
                self.cc = self.capability = None
        else:
            self.cc = self.capability = None

        # Query max threads
        try:
            self.max_threads = int(jl.seval(info["max_threads"]))
        except JuliaError:
            self.max_threads = None

        # Query UUID and PCI bus ID if available
        self.uuid = None
        self.pci_bus_id = None
        if info["uuid"] is not None:
            try:
                self.uuid = str(jl.seval(info["uuid"](int(device))))
            except JuliaError:
                self.uuid = None
        if info["pci_bus_id"] is not None:
            try:
                self.pci_bus_id = str(jl.seval(info["pci_bus_id"](int(device))))
            except JuliaError:
                self.pci_bus_id = None
        self.pci_domain_id = None
        self.pci_device_id = None
        if backend_name == "rocm":
            self.query_amd_device_identity()

        # Get the device and context
        try:
            self.backend_device = self.backend_mod.device()
        except Exception:
            self.backend_device = None
        if backend_name == "cuda":
            self.contextqueue = self.backend_mod.context
        # elif backend_name == "rocm":
        #     self.contextqueue = self.backend_mod.queue
        # elif backend_name == "oneapi":
        #     self.contextqueue = jl.seval(
        #         f"ZeCommandQueue(ZeContext(first(drivers())), devices(first(drivers()))[{int(device) + 1}]))"
        #     )
        elif backend_name == "metal":
            self.contextqueue = self.backend_mod.global_queue(self.backend_device)

        self.setup_streams(backend_name)

    def float_types(self):
        """Return the names of the floating-point types that kernels can use on this device, from low to high precision.

        Looked up in the table of GPUDiscovery.jl (``GPUDiscovery.known_types``) for the platform, the version of its
        Julia package and the device (its name and capability), without compiling or running anything. A type that
        depends on the device is included if the table cannot tell for this device.
        """
        float_types = jl.seval(f"""
            (backend_name, mod, index, name, capability) -> let D = Base.require({GPUDISCOVERY_PKGID})
                device = D.DeviceInfo(; platform=D.platform(backend_name), index, name,
                                      capability=capability === nothing ? nothing : VersionNumber(capability))
                # the version of the package used, which for CUDA is CUDACore (versioned as CUDA.jl) instead of CUDA.jl
                version = mod isa Module ? (; version=pkgversion(mod)) : (;)
                String[string(nameof(T)) for T in D.float_types(D.known_types(device; version...))]
            end
            """)
        index = int(self.last_selected_device) + (1 if self.backend_name == "cuda" else 0)  # 1-based
        return [str(t) for t in float_types(self.backend_name, self.backend_mod, index, self.name, self.capability)]

    def query_amd_device_identity(self):
        """Query the UUID and PCI location of the selected AMDGPU device, used by e.g. the AMDSMIObserver to find the device.

        The UUID and PCI information follow the same format as the HIP backend.
        """
        try:
            uuid_bytes, pci_domain, pci_bus, pci_device = jl.seval(
                """
                let props = AMDGPU.HIP.properties(AMDGPU.HIP.device())
                    (collect(reinterpret(UInt8, collect(props.uuid.bytes))),
                     Int(props.pciDomainID), Int(props.pciBusID), Int(props.pciDeviceID))
                end
                """
            )
            self.uuid = str(uuid.UUID(bytes=bytes(int(b) for b in uuid_bytes)))
            self.pci_domain_id = int(pci_domain)
            self.pci_bus_id = int(pci_bus)
            self.pci_device_id = int(pci_device)
        except (JuliaError, ValueError) as e:
            warn(f"Could not query the UUID and PCI information of the AMDGPU device: {e}")

    def __del__(self):
        # drop GPUArray references to let Julia GC handle them
        try:
            for a in self.allocations:
                del a
        except Exception:
            pass
        jl.seval("GC.gc()")

    # -------------------------
    # Memory and argument setup
    # -------------------------

    def ready_argument_list(self, arguments):
        """Convert arrays to GPU Array in Julia."""
        gpu_args = []
        for arg in arguments:
            try:
                if np.isscalar(arg):
                    # if not explicitly float64, it should be a float32 for GPU kernels
                    if isinstance(arg, float) and not isinstance(arg, np.float64):
                        arg = np.float32(arg)
                else:
                    arg = self.to_gpuarray(arg)
                gpu_args.append(arg)
                self.allocations.append(arg)
            except Exception as e:
                raise RuntimeError(f"Failed to move array to GPU: {e}")
        return gpu_args

    # -------------------------
    # Compilation
    # -------------------------

    def compile(self, kernel_instance):
        """Define Julia kernel function from kernel_instance.kernel_string."""
        kernel_code = kernel_instance.kernel_string
        kernel_name = kernel_instance.name
        self.kernel_source = kernel_instance.kernel_source

        # The kernel source is evaluated once, in a module of its own to avoid name conflicts. The tunable parameters are
        # passed to the kernel as `Val` arguments on launch, so that Julia compiles a specialization per configuration and
        # reuses everything else, instead of defining (and compiling) the whole module again for every configuration.
        try:
            if kernel_code not in self.kernel_modules:
                self.kernel_modules[kernel_code] = self.define_kernel_module(kernel_code)
            function = getattr(self.kernel_modules[kernel_code], kernel_name)
            return JuliaKernel(
                function, tuple(kernel_instance.params.values()), getattr(kernel_instance, "ndrange", None)
            )    # important: the order of params must match the order in the kernel definition
        except Exception as e:
            raise SkippableFailure(f"Failed to compile Julia kernel: {e} \n{kernel_code}")

    def define_kernel_module(self, kernel_code):
        """Evaluate the kernel source in a new anonymous Julia module (not bound in Main) and return the module."""
        # Extract all 'using' statements and check for required packages
        uses = []
        for line in kernel_code.splitlines():
            stripped = line.strip()
            # iterate over multiple using/import statements
            if stripped.startswith("using ") or stripped.startswith("import "):
                for part in stripped.split(","):
                    uses.append(part.replace("import ", "").replace("using ", "").strip())
        for package in uses:
            self.check_package_and_install(package, allow_install=False)
        return new_julia_module("KernelTunerUserKernel", f"{self.backend_using}\n{kernel_code}")

    # -------------------------
    # Kernel launch and timing
    # -------------------------

    def run_kernel(self, func, gpu_args, threads, grid, stream=None):
        """Launch a compiled Julia kernel."""
        self.launch_kernel_time = None  # reset host time for this kernel instance
        self.launch_kernel_time_start = None
        if func is None or not isinstance(func, JuliaKernel):
            raise RuntimeError("No Julia kernel compiled or provided.")

        args_tuple = tuple(gpu_args)
        julia_func = func.function
        params = func.params

        remove_trailing_ones = lambda tup: tup[
            : len(tup) - next((int(i) for i, x in enumerate(reversed(tup)) if x != 1), len(tup))
        ]

        # Kernel Tuner's grid is number of workgroups; KernelAbstractions' ndrange is number of global work items.
        # As in KernelAbstractions, the ndrange is the number of work items the problem needs (see `util.get_ndrange`):
        # the workgroups are the same as Kernel Tuner's grid, but KernelAbstractions skips the work items beyond the
        # ndrange, so that kernels need no bounds check. Without it (e.g. a kernel compiled without a kernel instance),
        # whole workgroups are launched.
        if len(grid) != len(threads):
            raise ValueError(f"grid and threads must have equal rank: {grid=}, {threads=}")
        global_size = func.ndrange
        if global_size is None:
            global_size = tuple(int(g) * int(t) for g, t in zip(grid, threads))
        global_size = tuple(int(n) for n in global_size)

        # prepare launch parameters, with the trailing dimensions of size 1 removed from both
        rank = max(len(remove_trailing_ones(global_size)), len(remove_trailing_ones(tuple(threads))), 1)
        ndrange = global_size[:rank]
        workgroupsize = tuple(int(t) for t in threads)[:rank]

        # run the kernel
        try:
            # the GPU timing events (CUDA, AMDGPU) are recorded in Julia directly around the launch
            self.launch_kernel_time, self.launch_kernel_time_start, start_evt, end_evt = self.launch_kernel(
                julia_func,
                args_tuple,
                params,
                ndrange,
                workgroupsize,
                int(self.smem_size),
                self.use_metal_buffer,
            )
            self._start_event = start_evt
            self._end_event = end_evt
        except JuliaError as e:
            if self.raise_errors:
                raise e
            else:
                raise SkippableFailure(f"Julia kernel launch failed for {params=}: {e}")

    def start_event(self):
        """Marks the start of a measurement (non-blocking).

        The GPU timing events (CUDA, AMDGPU) and Metal command buffers are recorded in Julia directly around the kernel
        launch in `run_kernel`, so that host-side work before the launch (e.g. Python to Julia calls, GC pauses) is
        not measured as GPU time.
        """
        self._host_start_time = perf_counter()
        self._start_event = None
        self._end_event = None

    def stop_event(self):
        """Marks the end of a measurement (non-blocking); the events are recorded in `run_kernel`."""
        pass

    def kernel_finished(self):
        """Returns True if the kernel has finished, False otherwise."""
        if self.backend_name == "cuda":
            if self._end_event is not None:
                return bool(self.backend_mod.isdone(self._end_event))
            return True
        elif self.backend_name == "rocm":
            if self._end_event is not None:
                # AMDGPU.HIP.hipEventQuery returns (hipError_t, bool)
                result = self.backend_mod.HIP.hipEventQuery(self._end_event)
                if isinstance(result, tuple) and len(result) >= 2:
                    return bool(result[1])
                return bool(result)
            return True
        elif self.backend_name == "metal":
            return bool(self.metal_kernel_finished())
        elif self.backend_name in ("oneapi", "cpu"):
            # No hardware events
            return True
        return True

    # @staticmethod
    def synchronize(self):
        try:
            self._host_time_julia = self.synchronize_gpu(self.launch_kernel_time_start)
            self._host_stop_time = perf_counter()
        except JuliaError as e:
            raise RuntimeError(f"Julia synchronize failed: {e}")

    # -------------------------
    # Memory utilities
    # -------------------------

    @staticmethod
    def memset(allocation, value, size):
        raise NotImplementedError("memset not yet implemented for Julia backend.")
        # try:
        #     jl.allocation_tmp = allocation
        #     jl.seval(f"CUDA.fill!(allocation_tmp, {int(value)})")
        #     del jl.allocation_tmp
        # except JuliaError as e:
        #     raise RuntimeError(f"Julia memset failed: {e}")

    @staticmethod
    def memcpy_dtoh(dest, src):
        """Perform a device to host memory copy."""
        try:
            if not isinstance(src, np.ndarray):
                # NumPy cannot view device memory, so on a (wrapped) GPU array `np.copyto` falls back to a very slow
                # generic conversion (seconds for a few million elements). Copy to a host `Array` in Julia instead,
                # of the type of `dest` (e.g. BFloat16, which NumPy has no dtype for, to float32), which NumPy can
                # then read through the buffer protocol without further copies.
                src = to_numpy(src, dest.dtype)
            np.copyto(dest, src)
        except JuliaError as e:
            raise RuntimeError(f"Julia memcpy_dtoh failed: {e}")

    @staticmethod
    def memcpy_htod(dest, src):
        """Perform a host to device memory copy."""
        helper.copy_to_device(dest, src)

    def copy_constant_memory_args(self, cmem_args):
        raise NotImplementedError(
            "Constant memory not yet supported in Julia backend. Submit a feature request if needed."
        )

    def copy_shared_memory_args(self, smem_args):
        raise NotImplementedError(
            "Shared memory not yet supported in Julia backend. Submit a feature request if needed."
        )
        # self.smem_size = int(smem_args.get("size", 0))

    def copy_texture_memory_args(self, texmem_args):
        raise NotImplementedError(
            "Texture memory not yet supported in Julia backend. Submit a feature request if needed."
        )

    # -------------------------
    # Helper functions
    # -------------------------

    @staticmethod
    def package_installed(package):
        """Checks if the Julia package is a direct dependency of the environment, without loading it."""
        return bool(jl.seval(f'Base.find_package("{package}") !== nothing'))

    @staticmethod
    def package_available(package):
        """Checks if the Julia package can be imported."""
        try:
            jl.seval(f"import {package}")
            return True
        except Exception:
            return False

    def install_platform_package(self, backend_name, packages, allow_install=True):
        """When Julia runs Python, install the package of a backend in the active Julia environment if it is missing.

        Uses ``GPUDiscovery.install``, which adds the package of the platform with Pkg, as the user would; for CUDA this
        is CUDA.jl, which contains CUDACore and NVML. Returns True if the packages are installed, False if they are
        missing and installation is not allowed.
        """
        missing = [package for package in packages if not self.package_installed(package)]
        if not missing:
            return True
        discovery = gpudiscovery()
        platform = discovery.platform(backend_name)
        package = f"{discovery.package_name(platform)}.jl"
        if not allow_install:
            warn(f"{package} not found in your Julia environment. Install it with `GPUDiscovery.install({platform})`.")
            return False
        warn(f"{', '.join(missing)} not found, installing {package} in the active Julia environment.")
        discovery.install(platform)
        return True

    def check_package_and_install(self, packages, allow_install=True, preferences=None):
        """Checks if the Julia package(s) are available, and installs the missing ones if not.

        Returns True if the packages are available, False if they are missing and installation is not allowed.

        ``preferences`` optionally maps package names to Julia preferences that are set before installing, e.g. to
        configure the CUDA toolkit JLLs. Packages that only appear in ``preferences`` are added as dependencies.
        """
        packages = [packages] if isinstance(packages, str) else list(packages)
        missing = [package for package in packages if not self.package_available(package)]
        preferences = {package: prefs for package, prefs in (preferences or {}).items() if not self.has_preferences(
            package, prefs
        )}
        if not missing and not preferences:
            return True
        add_command = "using Pkg; Pkg.add([" + ", ".join(f'\"{package}\"' for package in missing) + "])"
        if not allow_install:
            warn(f"{', '.join(missing)} not found in your Julia environment. Run `{add_command}` to install it.")
            return False
        if not missing:
            self.set_preferences(preferences)
            return True
        try:
            warn(f"{', '.join(missing)} not found, attempting to install it directly.")
            import juliapkg

            for package in missing:
                juliapkg.add(package)
            for package, package_preferences in preferences.items():
                # the preferences must be in place before installation, as CUDA.jl selects the toolkit at that point
                juliapkg.add(package, PREFERENCE_PACKAGES.get(package), preferences=package_preferences)
            juliapkg.resolve()
            for package in missing:
                jl.seval(f"import {package}")
            return True
        except Exception as e:
            raise ImportError(
                f"{', '.join(missing)} not found in your Julia environment. Run `{add_command}` to install it."
            ) from e

    def set_preferences(self, preferences):
        """Set the Julia preferences of packages that are installed already, e.g. of AMDGPU.jl's ROCm_Runtime.

        Only packages in the environment are configured: e.g. AMDGPU.jl before version 2.12 has no ROCm_Runtime, as it
        uses the local ROCm anyway. As all packages are installed, Julia resolves offline, which also works on compute
        nodes without internet. If this fails, the preferences are left unset with a warning.
        """
        import juliapkg

        preferences = {
            package: package_preferences
            for package, package_preferences in preferences.items()
            if jl.seval(
                f'Base.locate_package(Base.PkgId(Base.UUID("{PREFERENCE_PACKAGES[package]}"), "{package}")) !== nothing'
            )
        }
        if not preferences:
            return
        offline = os.environ.get("JULIA_PKG_OFFLINE")
        os.environ["JULIA_PKG_OFFLINE"] = "true"
        try:
            for package, package_preferences in preferences.items():
                juliapkg.add(package, PREFERENCE_PACKAGES.get(package), preferences=package_preferences)
            juliapkg.resolve()
        except Exception as e:
            for package in preferences:
                juliapkg.rm(package)
            warn(f"Could not set the Julia preferences {preferences}, continuing without them: {e}")
        finally:
            if offline is None:
                del os.environ["JULIA_PKG_OFFLINE"]
            else:
                os.environ["JULIA_PKG_OFFLINE"] = offline

    def has_preferences(self, package, preferences):
        """Whether the Julia preferences of ``package`` (in ``PREFERENCE_PACKAGES``) already have these values."""
        uuid = PREFERENCE_PACKAGES.get(package)
        if uuid is None:
            return False
        current = jl.seval(f'Dict(k => string(v) for (k, v) in Base.get_preferences(Base.UUID("{uuid}")))')
        return all(str(current.get(key, "")).lower() == str(value).lower() for key, value in preferences.items())

    def setup_streams(self, backend_name: str):
        """Set up stream and event attributes for observers."""
        # Optional: common KernelAbstractions stream abstraction
        try:
            self.stream = self.backend_mod.get_default_stream()
        except Exception:
            self.stream = None

        # Set up stream and event attributes for observers
        if backend_name == "cuda":
            self.stream = self.backend_mod.stream()
            self.start_evt = self.backend_mod.CuEvent
            self.end_evt = self.backend_mod.CuEvent
        elif backend_name == "rocm":
            self.stream = self.backend_mod.stream()
            self.start_evt = self.backend_mod.HIP.HIPEvent
            self.end_evt = self.backend_mod.HIP.HIPEvent
        elif backend_name == "oneapi":
            # OneAPI: no events available
            self.start_evt = None
            self.end_evt = None
        elif backend_name == "metal":
            self.start_evt = self.start_event
            self.end_evt = self.stop_event
        elif backend_name == "cpu":
            # CPU, use host-side timing
            self.start_evt = None
            self.end_evt = None
        else:
            raise NotImplementedError(f"Backend {backend_name} not supported in Julia backend.")

    def process_compiler_options(self, compiler_options=None):
        """Process the given compiler options."""
        self.raise_errors = False
        for c in compiler_options or []:
            if c.lower().startswith("raise_errors="):
                raise_errors_str = c.split("=", 1)[1].strip().lower()
                if raise_errors_str in ("true", "1", "yes"):
                    self.raise_errors = True
                elif raise_errors_str in ("false", "0", "no"):
                    self.raise_errors = False
                else:
                    raise ValueError(f"Invalid value for raise_errors: {raise_errors_str}. Use true/false.")
                compiler_options.remove(c)

    def verify_backends_with_options(self, compiler_options=None):
        """Choose the backend and verify that it is available.

        The backend is the one requested in the compiler options (e.g. ``compiler_options=["cuda"]``), otherwise the one
        chosen with GPUDiscovery.jl (see ``chosen_julia_backend``), otherwise the single GPU backend detected, otherwise
        the CPU backend.
        """
        self.backend_requested = True
        if compiler_options is not None and len(compiler_options) == 1:
            backend_name = julia_backend_name(compiler_options[0])
            if backend_name not in self.available_backends:
                raise ValueError(
                    f"Requested Julia backend '{compiler_options[0]}' not available. "
                    f"Available backends: {self.available_backends}"
                )
            return backend_name
        chosen = chosen_julia_backend()
        if chosen is not None:
            return chosen
        self.backend_requested = False
        gpu_backends = [backend for backend in self.available_backends if backend != "cpu"]
        if len(gpu_backends) > 1:
            raise ValueError(
                f"Multiple Julia GPU backends detected: {gpu_backends}. Choose one with the compiler options, e.g. "
                f"compiler_options=['{gpu_backends[0]}'], or with GPUDiscovery.jl: set the environment variable "
                f"GPUDISCOVERY_PLATFORM (e.g. to '{gpu_backends[0]}') or run `GPUDiscovery.set_platform!`."
            )
        return gpu_backends[0] if gpu_backends else "cpu"
