# Change Log
All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](http://semver.org/).

## Unreleased
- Require Python 3.12.2 or newer, Python 3.11 is no longer supported
- Add support for tuning kernels written in Python DSLs, such as Triton, Numba, Warp, Taichi, Tilus, TileLang, CuTe, cuTile, and CuPy (cupyx.jit), using `lang="generic_python"` and a `call_function`
- Detect kernels in Python files as `lang="generic_python"`, and detect the DSL of Python kernels to select a default `call_function` when none is given
- Add `parallel_compile` option to compile kernels in parallel threads before benchmarking them one after the other, supported by the CUDA backends and all Python DSLs. Numba, Warp, cuTile, CuTe, and Tilus kernels are compiled in worker processes instead of threads, Taichi kernels one at a time in the main thread
- Add `kernel_tuner.autotune` decorator that tunes Python DSL kernels inside an application when they are launched with a new tuning key, like `triton.autotune`, with optional verification and wisdom files in the format of Kernel Launcher to store tuning results. The decorator launches kernels with the same call functions as `tune_kernel`, also accepts a user-defined `call_function` (which supports kernels in other DSLs), and selects the best configuration by the `objective`
- Default call functions support the launch options of the DSLs (`num_ctas` and `maxnreg` for Triton, streams, shared memory, and TileLang factory arguments), and call functions can take a `launch` argument with these options
- Fix PyCUDA backend raising an error instead of skipping configurations that use too much shared memory
- Add support for PyTorch tensors and other objects implementing the CUDA Array Interface as kernel arguments in the cuda-python (nvcuda) backend
- Change PyCUDA backend to copy PyTorch CUDA tensors to a separate device allocation, the user's tensors are no longer modified by the kernel
- Fix output verification failing for PyTorch tensors as expected answers
- Fix outputs not being reset between kernel runs for PyTorch tensors in the PyCUDA backend

## [1.6.1] - 2026-12-09
- Fix HIP device UUID handling for integrated GPUs in #427
- Improved the Julia backend (#428):
  - GPU detection and backend selection now use GPUDiscovery.jl; backends are named `cuda`, `rocm`, `oneapi`, `metal` and `cpu` (legacy names still work in `compiler_options`).
  - Moved `detect_julia_gpu_backends` to `kernel_tuner.backends.julia`, removed the `julia_backend_available_*` functions, and replaced `supported_float_types` with `float_types()`.
  - Kernels launch only the required work items, as in KernelAbstractions.
  - Julia types can be tunable values (e.g. `"Float16"`), and outputs of types unsupported by NumPy (e.g. BFloat16) can be verified.
  - AMDGPU.jl uses a local ROCm when found (`KERNEL_TUNER_JULIA_LOCAL_ROCM=no` to disable).
  - The kernel source is evaluated once per tuning run, and nothing is defined in Julia's `Main`.
  - Fixed CUDA event timing, inferring the AMD backend from the kernel source, and the Metal observer on virtual GPUs.
- Fixed `run_kernel` with Julia vectors for `grid_div_x/y/z`.
- `block_size_names` accepts tuples and no longer modifies its input.
- The AMD observers use the `amdsmi` that ships with ROCm when it is not installed.
- Fixed a bug involving PyMoo calling CostFunc wrong.

## [1.6.0] - 2026-11-13
- Extended Julia functionality:
  - Implemented Julia observers for Metal, Nvidia and AMD energy measurements.
  - Improved timing stability. 
  - Include the new tests of #407, additional new and updated tests.
  - Fixed issue #423.
- Improved performance and data handling.
- Improved NVML and AMD observers.
- Improved signal handling.
- Added Python 3.15 support, dropped 3.10 support due to removed support from required dependencies. 
- Removed tomli dependency in favor of built-in tomllib.
- Fix `np.shuffle` crash and wrong return type in `Searchspace` distributed random and LHS samplers.

## [1.5.0] - 2026-08-20
- Kernel Tuner can now be used from Julia, [see KernelTuner.jl](https://github.com/KernelTuner/KernelTuner.jl)
- Support for tuning Julia kernels
- Julia compatibility layer


## [1.4.0] - 2026-06-18
- Add support for multi-objective optimization using Pymoo
- Add support for parallel tuning using Ray
- Add support for templated kernels in all CUDA / HIP backends
- Add LLaMEA-generated optimization algorithms
- Add AMDSMIObserver
- Fix to ensure CUDA backends and NVMLObserver use same device
- Fix bug blocking use of use_locked_clocks=True for NVMLObserver
- Fix bug in NVMLObserver to reset clocks during crash
- Add support for tuning SM count using cuda-python
- Change default CUDA backend to use cuda-python

## [1.3.3] - 2026-04-22
- No changes

## [1.3.2] - 2026-04-22
- Add initial support for scikit-optimize minimize methods (skopt)
- Handle special case where error is a tuple in cuda_error_check
- Fix overflow dual annealing
- Fix _find_bfloat16_if_available always returning None
- Updated cupyx namespace usage

## [1.3.1] - 2026-01-21
- Fix issue 335 ValueError: (...) is not in list during Bayesian optimization
- Remove error_message_searchspace_fully_observed message in BO
- Remove extraneous zero in HIP timings
- Recalculate metrics for each configuration in simulation runner
- Change test-python-package.yml to use macos-latest
- Clarify contribution guidelines regarding AI-generated code
- Use the new cuda-python modules
- Optimized searchspace operations
- Add new Hamming-adjacent neighborhood method
- Fix backward compatibility with the old restrictions function
- Fix bug in simulated annealing when dealing with negative objective values
- Replace bfloat16 dtype from bfloat16 package by one from ml_dtypes package
- Fix evaluation count in PyATF search strategies

## [1.3.0] - 2025-09-03
- Add support for user-defined optimization algorithms
- Add Hyperparameter tuning
- Add constrained optimization
- Add tunable constrained optimization algorithms
- Replace differential evolution strategy with new implementation

## [1.2.0] - 2025-07-17
- Add support for OpenMP
- Resolve regex calls warnings
- More user-friendly error messages for HIP backend
- Add support for 16-bit floats in HIP backend
- Fix display of invalid identifier name for tunable parameters on error
- Change Firefly algorithm to use negation instead of division
- Change CostFunc to return +inf when objective_higher_is_better
- Extended searchspace construction and input format support
- Fixes to documentation
- Fix to stop writing to cache file in simulation mode
- Fix error 'grid divisor cannot be integer' (issue #264)
- Re-add support for user-specified starting point
- Add default optimization direction for 'fitness' and 'cost'
- Improve warning on kernel source not found
- Use searchspace to check config validity in costfunc

## [1.1.3] - 2025-05-21
- Resolve deprecation warnings of regex library
- Support three-digit compute capability
- Add support for half and bfloat16 scalars in pyCUDA backend
- Bug fix issue with TunablePrecision and output verification

## [1.1.2] - 2025-04-08
- No changes

## [1.1.1] - 2025-04-08
- Add Numpy2 support

## [1.1.0] - 2025-04-04
- Add Tegra Observer to control clocks on Jetson devices
- Catch RuntimeError when importing from pyhip
- Read instant power in pwr_usage
- Register observer & correct clock setting
- Compiler backend uses g++ instead of gcc
- Improved OpenACC support
- Small improvements to searchspaces and simulation mode
- Simplify contributing info by @benvanwerkhoven in #255
- Support Python 3.12 and drop Python 3.8
- Add NCUObserver
- Update PMTObserver for latest PMT changes
- Fixed reading of graphics and memory clocks
- Tegra observer with continuous observer
- Base implementation for pmt continuous observer
- Add support for float16 to HIP backend
- Fixed out-of-date PMTContinuousObserver readings
- Fixed Hip local memory error handling
- Replaced PyHIP with new official python wrapper of ROCm HIP
- Update PowerSensor3 observer
- Add support for any case spelling of block size name defaults
- Updates to documentation
- Additional improvements to search space construction

## [1.0.0] - 2024-04-04
- HIP backend to support tuning HIP kernels on AMD GPUs
- Experimental features for mixed-precision and accuracy tuning
- Experimental features for OpenACC tuning
- Major speedup due to new parser and using revamped python-constraint for search space construction
- Implemented ability to use `PySMT` and `ATF` for searchspace building
- Added Poetry for dependency and build management
- Switched from `setup.py` and `setup.cfg` to `pyproject.toml` for centralized metadata, added relevant tests
- Updated GitHub Action workflows to use Poetry
- Updated dependencies, most notably NumPy is no longer version-locked as scikit-opt is no longer a dependency
- Documentation now uses `pyproject.toml` metadata, minor fixes and changes to be compatible with updated dependencies
- Set up Nox for testing on all supported Python versions in isolated environments
- Added linting information, VS Code settings and recommendations
- Discontinued use of `OrderedDict`, as all dictionaries in the Python versions used are already ordered
- Dropped Python 3.7 support

## [0.4.5] - 2023-06-01
### Added
- PMTObserver to measure power and energy on various platforms

### Changed
- Improved functionality for storing output and metadata files
- Updated PowerSensorObserver to support PowerSensor3
- Refactored interal interfaces of runners and backends
- Bugfix in interface to set objective and optimization direction

## [0.4.4] - 2023-03-09
### Added
- Support for using time_limit in simulation mode
- Helper functions for energy tuning
- Example to show ridge frequency and power-frequency model
- Functions to store tuning output and metadata

### Changed
- Changed what timings are stored in cache files
- No longer inserting partial loop unrolling factor of 0 in CUDA

## [0.4.3] - 2022-10-19
### Added
- A new backend that uses Nvidia cuda-python
- Support for locked clocks in NVMLObserver
- Support for measuring core voltages using NVML
- Support for custom preprocessor definitions
- Support for boolean scalar arguments in PyCUDA backend

### Changed
- Migrated from github.com/benvanwerkhoven to github.com/KernelTuner
- Significant update to the documentation pages
- Unified benchmarking loops across backends
- Backends are no longer context managers
- Replaced the method for measuring power consumption using NVML
- Improved NVML measurements of temperature and clock frequencies
- bugfix in parse_restrictions when using and/or in expressions
- bugfix in GreedyILS when using neighbor method "adjacent"
- bugfix in Bayesian Optimization for small problems

## [0.4.2] - 2022-05-23
### Added
- new optimization strategies: dual annealing, greedly ILS, ordered greedy MLS, greedy MLS
- support for constant memory in cupy backend
- constraint solver to cut down time spent in creating search spaces
- support for custom tuning objectives
- support for max_fevals and time_limit in strategy_options of all strategies

### Removed
- alternative Bayesian Optimization strategies that could not be used directly
- C++ wrapper module that was too specific and hardly used

### Changed
- string-based restrictions are compiled into functions for improved performance
- genetic algorithm, MLS, ILS, random, and simulated annealing use new search space object
- diff evo, firefly, PSO are initialized using population of all valid configurations
- all strategies except brute_force strictly adhere to max_fevals and time_limit
- simulated annealing adapts annealing schedule to max_fevals if supplied
- minimize, basinhopping, and dual annealing start from a random valid config

## [0.4.1] - 2021-09-10
### Added
- support for PyTorch Tensors as input data type for kernels
- support for smem_args in run_kernel
- support for (lambda) function and string for dynamic shared memory size
- a new Bayesian Optimization strategy

### Changed
- optionally store the kernel_string with store_results
- improved reporting of skipped configurations

## [0.4.0] - 2021-04-09
### Added
- support for (lambda) function instead of list of strings for restrictions
- support for (lambda) function instead of list for specifying grid divisors
- support for (lambda) function instead of tuple for specifying problem_size
- function to store the top tuning results
- function to create header file with device targets from stored results
- support for using tuning results in PythonKernel
- option to control measurements using observers
- support for NVML tunable parameters
- option to simulate auto-tuning searches from existing cache files
- Cupy backend to support C++ templated CUDA kernels
- support for templated CUDA kernels using PyCUDA backend
- documentation on tunable parameter vocabulary

## [0.3.2] - 2020-11-04
### Added
- support loop unrolling using params that start with loop_unroll_factor
- always insert "define kernel_tuner 1" to allow preprocessor ifdef kernel_tuner
- support for user-defined metrics
- support for choosing the optimization starting point x0 for most strategies

### Changed
- more compact output is printed to the terminal
- sequential runner runs first kernel in the parameter space to warm up device
- updated tutorials to demonstrate use of user-defined metrics

## [0.3.1] - 2020-06-11
### Added
- kernelbuilder functionality for including kernels in Python applications
- smem_args option for dynamically allocated shared memory in CUDA kernels

### Changed
- bugfix for Nvidia devices without internal current sensor

## [0.3.0] - 2019-12-20
### Changed
- fix for output checking, custom verify functions are called just once
- benchmarking now returns multiple results not only time
- more sophisticated implementation of genetic algorithm strategy
- how the "method" option is passed, now use strategy_options

### Added
- Bayesian Optimizaton strategy, use strategy="bayes_opt"
- support for kernels that use texture memory in CUDA
- support for measuring energy consumption of CUDA kernels
- option to set strategy_options to pass strategy specific options
- option to cache and restart from tuned kernel configurations cachefile

### Removed
- Python 2 support, it may still work but we no longer test for Python 2
- Noodles parallel runner

## [0.2.0] - 2018-11-16
### Changed
- no longer replacing kernel names with instance strings during tuning
- bugfix in tempfile creation that lead to too many open files error

### Added
- A minimal Fortran example and basic Fortran support
- Particle Swarm Optimization strategy, use strategy="pso" 
- Simulated Annealing strategy, use strategy="simulated_annealing" 
- Firefly Algorithm strategy, use strategy="firefly_algorithm" 
- Genetic Algorithm strategy, use strategy="genetic_algorithm" 

## [0.1.9] - 2018-04-18
### Changed
- bugfix for C backend for byte array arguments
- argument type mismatches throw warning instead of exception

### Added
- wrapper functionality to wrap C++ functions
- citation file and zenodo doi generation for releases

## [0.1.8] - 2017-11-23
### Changed
- bugfix for when using iterations smaller than 3
- the install procedure now uses extras, e.g. [cuda,opencl]
- option quiet makes tune_kernel completely quiet
- extensive updates to documentation

### Added
- type checking for kernel arguments and answers lists
- checks for reserved keywords in tunable paramters
- checks for whether thread block dimensions are specified
- printing units for measured time with CUDA and OpenCL
- option to print all measured execution times

## [0.1.7] - 2017-10-11
### Changed
- bugfix install when scipy not present
- bugfix for GPU cleanup when using Noodles runner
- reworked the way strings are handled internally

### Added
- option to set compiler name, when using C backend

## [0.1.6] - 2017-08-17
### Changed
- actively freeing GPU memory after tuning
- bugfix for 3D grids when using OpenCL

### Added
- support for dynamic parallelism when using PyCUDA
- option to use differential evolution optimization
- global optimization strategies basinhopping, minimize

## [0.1.5] - 2017-07-21
### Changed
- option to pass a fraction to the sample runner
- fixed a bug in memset for OpenCL backend

### Added
- parallel tuning on single node using Noodles runner
- option to pass new defaults for block dimensions
- option to pass a Python function as code generator
- option to pass custom function for output verification

## [0.1.4] - 2017-06-14
### Changed
- device and kernel name are printed by runner
- tune_kernel also returns a dict with environment info
- using different timer in C vector add example

## [0.1.3] - 2017-04-06
### Changed
- changed how scalar arguments are handled internally

### Added
- separate install and contribution guides

## [0.1.2] - 2017-03-29
### Changed
- allow non-tuple problem_size for 1D grids
- changed default for grid_div_y from None to block_size_y
- converted the tutorial to a Jupyter Notebook
- CUDA backend prints device in use, similar to OpenCL backend
- migrating from nosetests to pytest
- rewrote many of the examples to save results to json files

### Added
- full support for 3D grids, including option for grid_div_z
- separable convolution example

## [0.1.1] - 2017-02-10
### Changed
- changed the output format to list of dictionaries

### Added
- option to set compiler options

## [0.1.0] - 2016-11-02
### Changed
- verbose now also prints debug output when correctness check fails
- restructured the utility functions into util and core
- restructured the code to prepare for different strategies
- shortened the output printed by the tune_kernel
- allowing numpy integers for specifying problem size

### Added
- a public roadmap
- requirements.txt
- example showing GPU code unit testing with the Kernel Tuner
- support for passing a (list of) filenames instead of kernel string
- runner that takes a random sample of 10 percent
- support for OpenCL platform selection
- support for using tuning parameter names in the problem size

## [0.0.1] - 2016-06-14
### Added
- A function to type check the arguments to the kernel
- Example (convolution) that tunes the number of streams 
- Device interface to C functions, for tuning host code
- Correctness checks for kernels during tuning
- Function for running a single kernel instance
- CHANGELOG file
- Compute Cartesian product and process restrictions before main loop
- Python 3.5 compatible code, thanks to Berend
- Support for constant memory arguments to CUDA kernels
- Use of mocking in unittests
- Reporting coverage to codacy
- OpenCL support
- Documentation pages with Convolution and Matrix Multiply examples
- Inspecting device properties at runtime
- Basic Kernel Tuning functionality


