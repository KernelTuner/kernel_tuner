"""Helper data and functions for the Julia backend: the backends and their packages, and the CUDA toolkit to use.

These do not need Julia, so that the noxfile can use them. The GPUs are detected with GPUDiscovery.jl, see julia.py.
"""

import os
import shutil
import subprocess
from glob import glob
from re import search as regex_search
from warnings import warn

# The Julia backends by GPUDiscovery.jl platform name (`GPUDiscovery.platform_key`): their Julia package and module, and
# the Julia expressions to select and query a device. As in GPUDiscovery.jl, `ka_backend` is the KernelAbstractions
# backend and `arraytype` the array type. The backend-specific Julia functions are in `julia_helper_ext_<name>.jl`.
backend_map = {
    "cuda": {
        # CUDACore is the core of CUDA.jl (>= 6) without the CUDA libraries (cuBLAS, cuFFT, cuSOLVER etc.), which the
        # backend does not need. NVML is a separate, small package, used to query the device UUID.
        # An installed CUDA.jl is used instead, as it contains both, see julia_load_cuda.jl.
        "package": "CUDACore",
        "extra_packages": ["NVML"],
        "loader": "julia_load_cuda.jl",
        "module": "CUDACore",
        "ka_backend": "CUDABackend",
        "device_select": lambda d: f"CUDACore.device!({d})",
        "name": "CUDACore.name(CUDACore.device())",
        "max_threads": "CUDACore.attribute(CUDACore.device(), CUDACore.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)",
        "capability": "CUDACore.capability(CUDACore.device())",
        "uuid": lambda d: f"NVML.uuid(NVML.Device({d}))",
        "pci_bus_id": None,
        "arraytype": "CuArray",
    },
    "rocm": {
        "package": "AMDGPU",
        "module": "AMDGPU",
        "ka_backend": "ROCBackend",
        "device_select": lambda d: f"AMDGPU.device!(AMDGPU.devices()[{d}])",
        "name": "AMDGPU.HIP.name(AMDGPU.HIP.device())",
        "max_threads": "AMDGPU.HIP.attribute(AMDGPU.HIP.device(), AMDGPU.HIP.hipDeviceAttributeMaxThreadsPerBlock)",
        "capability": None,
        "uuid": None,
        "pci_bus_id": None,
        "arraytype": "ROCArray",
    },
    "oneapi": {
        "package": "oneAPI",
        "module": "oneAPI",
        "ka_backend": "oneAPIBackend",
        "device_select": lambda d: f"device!(devices(first(drivers()))[{d}])",
        "name": "oneAPI.name(oneAPI.device())",
        "max_threads": "oneAPI.compute_properties(oneAPI.device()).maxTotalGroupSize",
        "capability": None,
        "uuid": None,
        "pci_bus_id": None,
        "arraytype": "oneArray",
    },
    "metal": {
        "package": "Metal",
        "module": "Metal",
        "ka_backend": "MetalBackend",
        "device_select": lambda d: "Metal.device!(Metal.device())",  # only single device support in Metal.jl
        "name": "Metal.device().name",
        "max_threads": "Int(Metal.device().maxThreadsPerThreadgroup.width)",
        "capability": None,
        "uuid": None,
        "pci_bus_id": None,
        "arraytype": "MtlArray",
    },
    "cpu": {
        "package": None,
        "module": "CPU",
        "ka_backend": "CPU",
        "device_select": lambda d: "nothing",
        "name": "CPU",
        "max_threads": "1024",  # arbitrary as CPU doesn't have a max threads per block concept
        "capability": None,
        "uuid": None,
        "pci_bus_id": None,
        "arraytype": "Array",
    },
}


# GPUDiscovery.jl detects the GPU platforms (see `detect_julia_gpu_backends` in julia.py). It is loaded by its UUID, so
# that it also loads when it is a dependency of a package in the active environment (KernelTuner.jl), not in it itself.
GPUDISCOVERY = {"name": "GPUDiscovery", "uuid": "35fe4fa7-061b-484d-9f7a-b826fc0781f2", "version": "0.2"}


# UUIDs of the JLLs that provide the CUDA toolkit to CUDA.jl, these hold the preferences for using a local toolkit
CUDA_TOOLKIT_JLLS = {
    "CUDA_Runtime_jll": "76a88914-d11a-5bdc-97e0-2f5a05c973a2",
    "CUDA_Compiler_jll": "d1e2174e-dfdc-576e-b43e-73b79eb1aca8",
}
# environment variable to control the use of a local CUDA toolkit when the Julia backend installs CUDACore.jl
LOCAL_CUDA_TOOLKIT_ENV = "KERNEL_TUNER_JULIA_LOCAL_CUDA_TOOLKIT"
MIN_LOCAL_CUDA_TOOLKIT_VERSION = (12, 0)

# the package that provides ROCm to AMDGPU.jl (by default downloaded), it holds the preference for using a local ROCm
ROCM_RUNTIME = {"ROCm_Runtime": "3129f4d2-de71-4ff3-9833-76037e3ea355"}
# environment variable to control the use of a local ROCm by AMDGPU.jl
LOCAL_ROCM_ENV = "KERNEL_TUNER_JULIA_LOCAL_ROCM"
# UUIDs of the packages that the preferences of the Julia backend are set for
PREFERENCE_PACKAGES = {**CUDA_TOOLKIT_JLLS, **ROCM_RUNTIME}


def _cuda_version_from_output(command, pattern):
    """Run a command and parse a (major, minor) CUDA version from its output, None if this fails."""
    try:
        output = subprocess.check_output(command, stderr=subprocess.STDOUT, text=True, timeout=30)
    except (FileNotFoundError, PermissionError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    match = regex_search(pattern, output)
    return (int(match.group(1)), int(match.group(2))) if match else None


def cuda_driver_version():
    """Return the highest CUDA version supported by the NVIDIA driver as (major, minor), None if unknown."""
    return _cuda_version_from_output(["nvidia-smi"], r"CUDA Version:\s*(\d+)\.(\d+)")


def _toolkit_candidate_dirs():
    """Directories that may hold a CUDA toolkit, in the order that CUDA.jl (CUDA_Runtime_Discovery) searches them."""
    # if set, the environment variables override the discovery
    env_dirs = [
        os.environ[var] for var in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT") if os.path.isdir(os.environ.get(var, ""))
    ]
    if env_dirs:
        return list(dict.fromkeys(env_dirs))
    dirs = []
    ptxas = shutil.which("ptxas")
    if ptxas is not None:
        dirs.append(os.path.dirname(os.path.dirname(os.path.realpath(ptxas))))
    for base in ("/usr/local/cuda", "/opt/cuda"):
        dirs.extend(sorted(glob(f"{base}-*"), reverse=True))
        dirs.append(base)
    return [d for d in dict.fromkeys(dirs) if os.path.isdir(d)]


def _toolkit_is_complete(toolkit_dir):
    """Check that the toolkit has the components CUDA.jl needs: the compiler, runtime library and libdevice."""
    has_cudart = any(
        glob(os.path.join(toolkit_dir, pattern))
        for pattern in ("lib64/libcudart.so*", "lib/libcudart.so*", "targets/*/lib/libcudart.so*", "bin/cudart64_*.dll")
    )
    has_libdevice = bool(glob(os.path.join(toolkit_dir, "nvvm", "libdevice", "libdevice*.bc")))
    return has_cudart and has_libdevice


def find_local_cuda_toolkit():
    """Find a local CUDA toolkit that CUDA.jl can use with the installed driver.

    Returns a tuple of the toolkit directory and its (major, minor) version, or None if no compatible toolkit is found.
    """
    driver_version = cuda_driver_version()
    if driver_version is None:
        return None
    for toolkit_dir in _toolkit_candidate_dirs():
        ptxas = os.path.join(toolkit_dir, "bin", "ptxas.exe" if os.name == "nt" else "ptxas")
        if not os.path.isfile(ptxas) or not _toolkit_is_complete(toolkit_dir):
            continue
        version = _cuda_version_from_output([ptxas, "--version"], r"release (\d+)\.(\d+)")
        # like CUDA.jl, rely on minor version compatibility: the toolkit major version may not exceed the driver's
        if version is not None and MIN_LOCAL_CUDA_TOOLKIT_VERSION <= version and version[0] <= driver_version[0]:
            return toolkit_dir, version
    return None


def local_cuda_toolkit_preferences():
    """Return the juliapkg preferences that make CUDA.jl use a local CUDA toolkit instead of downloading one.

    Controlled by the environment variable ``KERNEL_TUNER_JULIA_LOCAL_CUDA_TOOLKIT``: "auto" (default) uses a compatible
    local toolkit if one is found, "yes" always uses the local toolkit, "no" lets CUDA.jl download the toolkit.
    Returns None if the toolkit should be downloaded.
    """
    setting = os.environ.get(LOCAL_CUDA_TOOLKIT_ENV, "auto").strip().lower()
    if setting in ("no", "false", "0", "off"):
        return None
    if setting not in ("yes", "true", "1", "on"):
        if setting != "auto":
            warn(
                f"Unknown value '{setting}' for {LOCAL_CUDA_TOOLKIT_ENV}, expected 'auto', 'yes' or 'no'. Using 'auto'."
            )
        toolkit = find_local_cuda_toolkit()
        if toolkit is None:
            return None
        toolkit_dir, (major, minor) = toolkit
        warn(
            f"Using the local CUDA {major}.{minor} toolkit at {toolkit_dir} for CUDA.jl instead of downloading one. "
            f"Set {LOCAL_CUDA_TOOLKIT_ENV}=no before the first use of the Julia backend to download it instead."
        )
    return {name: {"local": "true"} for name in CUDA_TOOLKIT_JLLS}


def find_local_rocm():
    """Find a local ROCm installation with HIP, where AMDGPU.jl (ROCm_Runtime_Discovery) looks too; None if not found."""
    roots = [os.environ.get(var) for var in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH")] + ["/opt/rocm"]
    for root in filter(None, roots):
        if glob(os.path.join(root, "lib", "libamdhip64.so*")):
            return root
    return None


def local_rocm_preferences():
    """Return the juliapkg preferences that make AMDGPU.jl use a local ROCm instead of downloading one.

    AMDGPU.jl downloads ROCm by default, which fails to load when a process also has the local ROCm loaded (e.g. by the
    HIP backend or a ROCm module in ``LD_LIBRARY_PATH``), and may not match the local driver. Controlled by the
    environment variable ``KERNEL_TUNER_JULIA_LOCAL_ROCM``: "auto" (default) uses the local ROCm if one is found, "yes"
    always uses it, "no" lets AMDGPU.jl download ROCm. Returns None if ROCm should be downloaded.
    """
    setting = os.environ.get(LOCAL_ROCM_ENV, "auto").strip().lower()
    if setting in ("no", "false", "0", "off"):
        return None
    if setting not in ("yes", "true", "1", "on"):
        if setting != "auto":
            warn(f"Unknown value '{setting}' for {LOCAL_ROCM_ENV}, expected 'auto', 'yes' or 'no'. Using 'auto'.")
        if find_local_rocm() is None:
            return None
    return {name: {"local": "true"} for name in ROCM_RUNTIME}
