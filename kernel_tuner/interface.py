"""Kernel Tuner interface module.

This module contains the main functions that Kernel Tuner
offers to its users.

Author
------
Ben van Werkhoven <b.vanwerkhoven@esciencenter.nl>

Copyright and License
---------------------
* Copyright 2016 Netherlands eScience Center

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import importlib
import logging
import os
from argparse import ArgumentParser
from ast import literal_eval
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy

import kernel_tuner.core as core
import kernel_tuner.util as util
from kernel_tuner.accuracy import Tunable
from kernel_tuner.file_utils import get_input_file, get_t4_metadata, get_t4_results, import_class_from_file
from kernel_tuner.kernel_sources.kernel_source import KernelSource
from kernel_tuner.language import Language
from kernel_tuner.searchspace import Searchspace
from kernel_tuner.util import get_objective_defaults

try:
    import torch
except ImportError:
    torch = util.TorchPlaceHolder()

from kernel_tuner.strategies.wrapper import OptAlgWrapper

environment_key_parallel = "KERNEL_TUNER_PARALLEL"

_STRATEGY_IMPORTS = {
    "brute_force": "kernel_tuner.strategies.brute_force",
    "random_sample": "kernel_tuner.strategies.random_sample",
    "minimize": "kernel_tuner.strategies.minimize",
    "basinhopping": "kernel_tuner.strategies.basinhopping",
    "diff_evo": "kernel_tuner.strategies.diff_evo",
    "genetic_algorithm": "kernel_tuner.strategies.genetic_algorithm",
    "greedy_mls": "kernel_tuner.strategies.greedy_mls",
    "ordered_greedy_mls": "kernel_tuner.strategies.ordered_greedy_mls",
    "greedy_ils": "kernel_tuner.strategies.greedy_ils",
    "dual_annealing": "kernel_tuner.strategies.dual_annealing",
    "mls": "kernel_tuner.strategies.mls",
    "pso": "kernel_tuner.strategies.pso",
    "simulated_annealing": "kernel_tuner.strategies.simulated_annealing",
    "skopt": "kernel_tuner.strategies.skopt",
    "firefly_algorithm": "kernel_tuner.strategies.firefly_algorithm",
    "bayes_opt": "kernel_tuner.strategies.bayes_opt",
    "pyatf_strategies": "kernel_tuner.strategies.pyatf_strategies",
    "hybrid_vndx": "kernel_tuner.strategies.gen_hybrid_vndx",
    "adaptive_tabu_greywolf": "kernel_tuner.strategies.gen_adaptive_tabu_greywolf",
    "nsga2": "kernel_tuner.strategies.pymoo_minimize",
    "nsga3": "kernel_tuner.strategies.pymoo_minimize",
}

_STRATEGY_PARALLEL = ["brute_force", "random_sample", "diff_evo", "genetic_algorithm", "pso", "firefly_algorithm"]


def _strategy_import_error(strategy_name, module_path, err):
    base_msg = (
        f"Failed to import strategy '{strategy_name}' from '{module_path}'. "
        "This strategy may require optional dependencies that are not installed."
    )
    return ImportError(f"{base_msg} Original error: {err}")


class _LazyStrategyModule:
    def __init__(self, name, module_path):
        self._name = name
        self._module_path = module_path
        self._module = None

    def _load(self):
        if self._module is None:
            try:
                self._module = importlib.import_module(self._module_path)
            except ImportError as err:
                raise _strategy_import_error(self._name, self._module_path, err)
        return self._module

    def __getattr__(self, attr):
        return getattr(self._load(), attr)

    def __repr__(self):
        return f"<lazy strategy module '{self._name}'>"


strategy_map = {name: _LazyStrategyModule(name, path) for name, path in _STRATEGY_IMPORTS.items()}


class Options(dict):
    """read-only class for passing options around."""

    def __getattr__(self, name):
        if not name.startswith("_"):
            return self[name]
        return super(Options, self).__getattr__(name)

    def __deepcopy__(self, _):
        return self


_kernel_options = Options(
    [
        ("kernel_name", ("""The name of the kernel in the code.""", "string")),
        (
            "kernel_source",
            (
                """The CUDA, OpenCL, HIP, C or Python DSL kernel code.
            It is allowed for the code to be passed as a string, a filename, a function
            that returns a string of code, or a list when the code needs auxilliary files.
            In the case of a kernel in a Python DSL such as Triton, only a filename is accepted.

            To support combined host and device code tuning, a list of
            filenames can be passed. The first file in the list should be the
            file that contains the host code. The host code is assumed to
            include or read in any of the files in the list beyond the first.
            The tunable parameters can be used within all files.

            Another alternative is to pass a code generating function.
            The purpose of this is to support the use of code generating
            functions that generate the kernel code based on the specific
            parameters. This function should take one positional argument,
            which will be used to pass a dict containing the parameters.
            The function should return a string with the source code for
            the kernel.""",
                "string or list and/or callable",
            ),
        ),
        (
            "lang",
            (
                """Specifies the language used for GPU kernels. The kernel_tuner
        automatically detects the language, but if it fails, you may specify
        the language using this argument, currently supported: "CUDA", "CuPy",
        "nvcuda", "OpenCL", "HIP", "C", or "Generic_Python". Kernels in Python
        files (.py) are detected as "Generic_Python".""",
                "string",
            ),
        ),
        (
            "problem_size",
            (
                """The size of the domain from which the grid dimensions
            of the kernel are computed.

            This can be specified using an int, string, function, or
            1,2,3-dimensional tuple.

            In general, do not divide the problem_size yourself by the thread block sizes.
            Kernel Tuner does this for you based on tunable parameters,
            called "block_size_x", "block_size_y", and "block_size_z".
            If more or different parameters divide the grid dimensions use
            grid_div_x/y/z options to specify this.

            In most use-cases the problem_size is specified using a single integer
            or a tuple of integers,
            but Kernel Tuner supports more advanced use cases where the problem_size
            itself depends on the tunable parameters in some way.

            You are allowed to use a function or string to specify the problem_size.
            A function should accept a dictionary with the tunable parameters
            for this kernel configuration and directly return a tuple
            that specifies the problem size in all dimensions.

            When passing a string, you are allowed to write Python
            arithmetic and use the names of tunable parameters as variables
            in these expressions. Kernel Tuner will replace instances of the tunable
            parameters with their current value when computing the grid dimensions.
            This option exists for convenience, but do note that using a lambda
            function is probably safer. The string notation should only return
            the problem size for one dimension, but can be used inside
            a tuple, possibly in combination with integers or more strings in
            different dimensions.

            See the reduction CUDA example for an example use of this feature.""",
                "callable, string, int, or tuple(int or string, ..)",
            ),
        ),
        (
            "arguments",
            (
                """A list of kernel arguments, use numpy arrays for
            arrays, use numpy.int32 or numpy.float32 for scalars. When the language
            Generic Python is used, Torch Tensors and built-in Python data types are also 
            excepted""",
                "list",
            ),
        ),
        (
            "grid_div_x",
            (
                """A list of names of the parameters whose values divide
            the grid dimensions in the x-direction.
            The product of all grid divisor expressions is computed before dividing
            the problem_size in that dimension. Also note that the divison is treated
            as a float divison and resulting grid dimensions will be rounded up to
            the nearest integer number.

            Arithmetic expressions can be
            used if necessary inside the string containing a parameter name. For
            example, in some cases you may want to divide the problem size in the
            x-dimension with the number of warps rather than the number of threads
            in a block, in such cases one could for example use ["block_size_x/32"].
            Another option is to pass a function to grid_div_x that accepts a
            dictionary with the tunable parameters and returns the grid divisor
            in this dimension, for example: grid_div_x=lambda p:p["block_size_x"]/32.

            If not supplied, ["block_size_x"] will be used by default, if you do not
            want any grid x-dimension divisors pass an empty list.""",
                "callable or list",
            ),
        ),
        (
            "grid_div_y",
            (
                """A list of names of the parameters whose values divide
            the grid dimensions in the y-direction, ["block_size_y"] by default.
            If you do not want to divide the problem_size, you should pass an empty list.
            See grid_div_x for more details.""",
                "list",
            ),
        ),
        (
            "grid_div_z",
            (
                """A list of names of the parameters whose values divide
            the grid dimensions in the z-direction, ["block_size_z"] by default.
            If you do not want to divide the problem_size, you should pass an empty list.
            See grid_div_x for more details.""",
                "list",
            ),
        ),
        (
            "smem_args",
            (
                """CUDA-specific feature for specifying shared memory options
            to the kernel. At the moment only 'size' is supported, but setting the
            shared memory configuration on Kepler GPUs for example could be added
            in the future. Size should denote the number of bytes for to use when
            dynamically allocating shared memory.""",
                "dict(string: numpy object)",
            ),
        ),
        (
            "cmem_args",
            (
                """CUDA-specific feature for specifying constant memory
            arguments to the kernel. In OpenCL these are handled as normal
            kernel arguments, but in CUDA you can copy to a symbol. The way you
            specify constant memory arguments is by passing a dictionary with
            strings containing the constant memory symbol name together with numpy
            objects in the same way as normal kernel arguments.""",
                "dict(string: numpy object)",
            ),
        ),
        (
            "texmem_args",
            (
                """CUDA-specific feature for specifying texture memory
            arguments to the kernel. You specify texture memory arguments by passing a
            dictionary with strings containing the texture reference name together with
            the texture contents. These contents can be either simply a numpy object,
            or a dictionary containing the numpy object under the key 'array' plus the
            configuration options 'filter_mode' ('point' or 'linear), 'address_mode'
            (a list of 'border', 'clamp', 'mirror', 'wrap' per axis),
            'normalized_coordinates' (True/False).""",
                "dict(string: numpy object or dict)",
            ),
        ),
        (
            "block_size_names",
            (
                """A list of strings that replace the defaults for the names
            that denote the thread block dimensions. If not passed, the behavior
            defaults to ``["block_size_x", "block_size_y", "block_size_z"]``""",
                "list(string)",
            ),
        ),
        (
            "defines",
            (
                """A dictionary containing the preprocessor definitions inserted into
            the source code. The keys should the definition names and each value should be either a string or
            a function that returns a string. If an emtpy dictionary is passed, no definitions are inserted.
            If None is passed, each tunable parameter is inserted as a preprocessor definition.""",
                "dict",
            ),
        ),
        (
            "call_function",
            (
                """When the language Generic Python is used, a call function that calls the kernel in the Python
        DSL. If not specified, the DSL of the kernel is detected from its decorators or base classes and
        a default call function from kernel_tuner.utils.call_functions is used. Supported DSLs are
        Triton, Numba, CuPy (cupyx.jit), Warp, Taichi, CuTe, Tilus, TileLang, and cuTile.
        The call function receives three positional arguments: kernel_function, the kernel with the
        values of the tunable parameters inserted; args, the list of kernel arguments; and kwargs, a
        dictionary with the tunable parameters that are also arguments of the kernel. Optionally, the
        call function can take the arguments grid and threads, the grid and thread block dimensions
        computed by Kernel Tuner, and params, a dictionary with the tunable parameters of the
        configuration, in this order and with these names.""",
                "function",
            ),
        ),
    ]
)

_tuning_options = Options(
    [
        (
            "tune_params",
            (
                """A dictionary containing the parameter names as keys,
            and lists of possible parameter settings as values.
            Kernel Tuner will try to compile and benchmark all possible
            combinations of all possible values for all tuning parameters.
            This typically results in a rather large search space of all
            possible kernel configurations.

            For each kernel configuration, each tuning parameter is
            replaced at compile-time with its current value.
            Currently, Kernel Tuner uses the convention that the following
            list of tuning parameters are used as thread block dimensions:

                * "block_size_x"   thread block (work group) x-dimension
                * "block_size_y"   thread block (work group) y-dimension
                * "block_size_z"   thread block (work group) z-dimension

            Options for changing these defaults may be added later. If you
            don't want the thread block dimensions to be compiled in, you
            may use the built-in variables blockDim.xyz in CUDA or the
            built-in function get_local_size() in OpenCL instead.""",
                "dict( string : [...]",
            ),
        ),
        (
            "restrictions",
            (
                """An option to limit the search space with restrictions.
        The restrictions can be specified using a function or a list of strings.
        The function should take one argument, namely a dictionary with the
        tunable parameters of the kernel configuration, if the function returns
        True the configuration is considered to be part of the search space, or
        False otherwise.
        The other way to specify restrictions is using a list of strings
        containing boolean expression that must be satisfied by the kernel
        configuration. These expressions must all be true for the configuration
        to be part of the search space. For example:
        restrictions=["block_size_x==block_size_y*tile_size_y"] limits the
        search to configurations where the block_size_x equals the product
        of block_size_y and tile_size_y.
        The default is None.""",
                "callable or list(strings)",
            ),
        ),
        (
            "answer",
            (
                """A list of arguments, similar to what you pass to arguments,
        that contains the expected output of the kernel after it has executed
        and contains None for each argument that is input-only. The expected
        output of the kernel will then be used to verify the correctness of
        each kernel in the parameter space before it will be benchmarked.""",
                "list",
            ),
        ),
        (
            "atol",
            (
                """The maximum allowed absolute difference between two elements
        in the output and the reference answer, as passed to numpy.allclose().
        Ignored if you have not passed a reference answer. Default value is
        1e-6, that is 0.000001.""",
                "float",
            ),
        ),
        (
            "verify",
            (
                """Python function used for output verification. By default,
        numpy.allclose is used for output verification, if this does not suit
        your application, you can pass a different function here.

        The function is expected to have two positional arguments. The first
        is the reference result, the second is the output computed by the
        kernel being verified. The types of these arguments depends on the
        type of the output arguments you are verifying. The function may also
        have an optional argument named atol, to which the value will be
        passed that was specified using the atol option to tune_kernel.
        The function should return True when the output passes the test, and
        False when the output fails the test.""",
                "func(ref, ans, atol=None)",
            ),
        ),
        (
            "strategy",
            (
                """Specify the strategy to use for searching through the
        parameter space, choose from:

            * "basinhopping" Basin Hopping
            * "bayes_opt" Bayesian Optimization
            * "brute_force" (default) iterates through the entire search space
            * "minimize" uses a local minimization algorithm
            * "dual annealing" dual annealing
            * "diff_evo" differential evolution
            * "firefly_algorithm" firefly algorithm strategy
            * "genetic_algorithm" a genetic algorithm optimization
            * "greedy_ils" greedy randomized iterative local search
            * "greedy_mls" greedy randomized multi-start local search
            * "mls" best-improvement multi-start local search
            * "ordered_greedy_mls" multi-start local search that uses a fixed order
            * "pso" particle swarm optimization
            * "random_sample" takes a random sample of the search space
            * "simulated_annealing" simulated annealing strategy
            * "skopt" uses the minimization methods from `skopt`
            * "HybridVNDX" a hybrid variable neighborhood descent strategy
            * "AdaptiveTabuGreyWolf" an adaptive tabu-guided grey wolf optimization strategy

        Strategy-specific parameters and options are explained under strategy_options.

        """,
                "",
            ),
        ),
        (
            "strategy_options",
            (
                """A dict with options specific to the selected tuning strategy.

            All strategies support the following two options:

            1. "max_fevals": the maximum number of unique valid function evaluations (i.e. compiling and
            benchmarking a kernel configuration) the strategy is allowed to perform as part of the optimization.
            Note that some strategies implement a default max_fevals of 100.

            2. "time_limit": the maximum amount of time in seconds the strategy is allowed to spent on trying to
            find the optimal kernel configuration. There is no default time limit.

            Strategy specific options are explained in :ref:`optimizations`.

    """,
                "dict",
            ),
        ),
        (
            "iterations",
            (
                """The number of times a kernel should be executed and
        its execution time measured when benchmarking a kernel, 7 by default.""",
                "int",
            ),
        ),
        (
            "objective",
            (
                """Optimization objective to sort results on, consisting of a string
            that also occurs in results as a metric or observed quantity, default 'time'.
            Please see :ref:`objectives`.""",
                "str | list[str]",
            ),
        ),
        (
            "objective_higher_is_better",
            (
                """boolean that specifies whether the objective should
            be maximized (True) or minimized (False), default False.""",
                "bool | list[bool]",
            ),
        ),
        (
            "verbose",
            (
                """Sets whether or not to report about configurations that
        were skipped during the search. This could be due to several reasons:

            * kernel configuration fails one or more restrictions
            * too many threads per thread block
            * too much shared memory used by the kernel
            * too many resources requested for launch

        verbose is False by default.""",
                "bool",
            ),
        ),
        (
            "cache",
            (
                """Filename for the cache to persistently store benchmarked configurations.
        Filename uses suffix ".json", which is appended if missing.
        If the file exists, it is read and tuning continues from this file. Please see :ref:`cache`.
        """,
                "string",
            ),
        ),
        ("metrics", ("specifies user-defined metrics, please see :ref:`metrics`.", "dict")),
        ("simulation_mode", ("Simulate an auto-tuning search from an existing cachefile", "bool")),
        ("seed", ("""The random seed.""", "int")),
        (
            "parallel",
            (
                "Set to `True` or an integer to enable parallel tuning. If set to an integer, this will be the number of parallel workers.",
                "int|bool",
            ),
        ),
        (
            "parallel_compile",
            (
                """Set to `True` or an integer to compile kernels in parallel threads on the local machine, before
                benchmarking them one after the other. If set to an integer, this will be the number of threads,
                otherwise the number of CPU cores is used. Kernels are compiled in parallel when the search
                strategy evaluates multiple configurations at once, such as brute_force, random_sample, and
                population-based strategies. Numba, Warp, cuTile, CuTe, and Tilus kernels are compiled in
                worker processes instead of threads, Taichi kernels one at a time. Cannot be combined with
                `parallel` or `simulation_mode`.""",
                "int|bool",
            ),
        ),
        (
            "observers",
            (
                """A list of Observers to use during tuning, please see :ref:`observers`.
                Each entry must be either: an instance of :class:`BenchmarkObserver` or a callable (e.g., lambda) returning a :class:`BenchmarkObserver`. """,
                "list",
            ),
        ),
    ]
)

_device_options = Options(
    [
        (
            "device",
            (
                """CUDA/OpenCL device to use, in case you have multiple
        CUDA-capable GPUs or OpenCL devices you may use this to select one,
        0 by default. Ignored if you are tuning host code by passing
        lang="C".""",
                "int",
            ),
        ),
        (
            "platform",
            (
                """OpenCL platform to use, in case you have multiple
        OpenCL platforms you may use this to select one,
        0 by default. Ignored if not using OpenCL. """,
                "int",
            ),
        ),
        (
            "quiet",
            (
                """Control whether or not to print to the console which
        device is being used, False by default""",
                "boolean",
            ),
        ),
        (
            "compiler",
            (
                """A string containing your preferred compiler,
        only effective with lang="C". """,
                "string",
            ),
        ),
        (
            "compiler_options",
            (
                """A list of strings that specify compiler
        options.""",
                "list(string)",
            ),
        ),
    ]
)


def _get_docstring(opts):
    docstr = ""
    for k, v in opts.items():
        docstr += "    :param " + k + ": " + v[0] + "\n"
        docstr += "    :type " + k + ": " + v[1] + "\n\n"
    return docstr


_tune_kernel_docstring = (
    """ Tune a GPU kernel given a set of tunable parameters

%s

    :returns: A list of dictionaries of all executed kernel configurations and their
        execution times. And a dictionary with information about the environment
        in which the tuning took place. This records device name, properties,
        version info, and so on.
    :rtype: list(dict()), dict()

"""
    % _get_docstring(_kernel_options)
    + _get_docstring(_tuning_options)
    + _get_docstring(_device_options)
)


def tune_kernel(
    kernel_name,
    kernel_source,
    problem_size,
    arguments,
    tune_params,
    grid_div_x=None,
    grid_div_y=None,
    grid_div_z=None,
    restrictions=None,
    answer=None,
    atol=1e-6,
    verify=None,
    verbose=False,
    lang=None,
    device=0,
    platform=0,
    smem_args=None,
    cmem_args=None,
    texmem_args=None,
    compiler=None,
    compiler_options=None,
    defines=None,
    log=None,
    iterations=7,
    block_size_names=None,
    quiet=False,
    strategy=None,
    strategy_options=None,
    cache=None,
    metrics=None,
    simulation_mode=None,
    parallel=None,
    parallel_compile=None,
    observers=None,
    objective=None,
    objective_higher_is_better=None,
    objectives=None,
    seed=None,
    call_function=None,
):
  
    start_overhead_time = perf_counter()
    if log:
        logging.basicConfig(filename=kernel_name + datetime.now().strftime("%Y%m%d-%H:%M:%S") + ".log", level=log)

    kernelsource = KernelSource(kernel_name, kernel_source, lang, defines, util.normalize_call_function(call_function))

    # Convert Julia types
    if lang is not None and lang.upper() == "JULIA":
        # TODO implement & test the case where Kernel Tuner is called from Julia but the target language is not Julia
        # convert scalars without explicit types to numpy scalars
        arguments = [numpy.array(a)[()] if numpy.isscalar(a) else a for a in arguments]
        tune_params = util.julia_list_of_pairs_to_dict(tune_params)
        if answer is not None and not isinstance(answer, Tunable):
            answer = [
                numpy.array(a) if isinstance(a, (list, tuple)) else a
                for a in util.possible_julia_vector_to_list(answer)
            ]
        grid_div_x = util.possible_julia_vector_to_list(grid_div_x)
        grid_div_y = util.possible_julia_vector_to_list(grid_div_y)
        grid_div_z = util.possible_julia_vector_to_list(grid_div_z)
        if strategy_options is not None:
            strategy_options = dict([tuple([k, util.possible_julia_vector_to_list(o)]) for k, o in strategy_options])
    restrictions = util.possible_julia_vector_to_list(restrictions)
    block_size_names = util.possible_julia_vector_to_list(block_size_names)

    _check_user_input(kernel_name, kernelsource, arguments, block_size_names)

    if objectives:
        if isinstance(objectives, dict):
            objective = list(objectives.keys())
            objective_higher_is_better = list(objectives.values())
        else:
            raise ValueError("objectives should be a dict of (objective, higher_is_better) pairs")
    else:
        objective, objective_higher_is_better = get_objective_defaults(objective, objective_higher_is_better)
        if isinstance(objective, str):
            objective = [objective]
        if isinstance(objective_higher_is_better, bool):
            objective_higher_is_better = [objective_higher_is_better]

    assert isinstance(objective, list)
    assert isinstance(objective_higher_is_better, list)
    assert len(objective) == len(objective_higher_is_better)

    # check for forbidden names in tune parameters
    util.check_tune_params_list(tune_params, observers, simulation_mode=simulation_mode)

    # check whether block_size_names are used, many Python DSLs do not use thread block dimensions
    block_size_names = util.check_block_size_params_names_list(
        block_size_names, tune_params, warn_if_unused=kernelsource.lang != Language.GENERIC_PYTHON
    )

    # ensure there is always at least three names
    block_size_names = util.append_default_block_size_names(block_size_names)

    # if Julia, infer the Julia backend from the kernelsource
    if kernelsource.lang.upper() == "JULIA":
        if compiler_options is None:
            try:
                compiler_options = [kernelsource.infer_julia_backend()]
            except ValueError:
                pass

    # sort all the options into separate dicts
    opts = locals()
    kernel_options = Options([(k, opts[k]) for k in _kernel_options.keys()])
    tuning_options = Options([(k, opts[k]) for k in _tuning_options.keys()])
    device_options = Options([(k, opts[k]) for k in _device_options.keys()])

    # copy some values from strategy_options
    searchspace_construction_options = {}
    max_fevals = None
    time_limit = None

    if strategy_options:
        if "max_fevals" in strategy_options:
            max_fevals = strategy_options["max_fevals"]
            tuning_options["max_fevals"] = max_fevals  # TODO: Is this used?
        if "time_limit" in strategy_options:
            time_limit = strategy_options["time_limit"]
            tuning_options["time_limit"] = time_limit  # TODO: Is this used?
        if "searchspace_construction_options" in strategy_options:
            searchspace_construction_options = strategy_options["searchspace_construction_options"]

    # log the user inputs
    logging.debug("tune_kernel called")
    logging.debug("kernel_options: %s", util.get_config_string(kernel_options))
    logging.debug("tuning_options: %s", util.get_config_string(tuning_options))
    logging.debug("device_options: %s", util.get_config_string(device_options))

    # the user-specific call function may of may not have optional grid, threads and params
    # arguments. We normalize it so that it always accepts all arguments.
    kernel_options.call_function = util.normalize_call_function(kernel_options.call_function)

    # check whether the selected strategy and options are valid
    # (a falsy strategy means the default brute_force strategy is used)
    strategy = strategy or "brute_force"
    strategy_string = strategy
    if strategy in strategy_map:
        strategy = strategy_map[strategy]
    elif hasattr(strategy, "tune") and callable(strategy.tune):
        # user-defined strategy
        pass
    else:
        raise ValueError(f"Unkown strategy {strategy}, must be one of: {', '.join(list(strategy_map.keys()))}")

    # ensure strategy_options is an Options object
    tuning_options.strategy_options = Options(strategy_options or {})

    # select the runner for this job based on input
    tuning_options.simulated_time = 0

    # Get runner from environment if possible
    if parallel is None:
        parallel = bool(os.environ.get(environment_key_parallel))

    # Create runner
    if parallel and simulation_mode:
        raise ValueError("Enabling `parallel` and `simulation_mode` together is not supported")
    if parallel_compile and (parallel or simulation_mode):
        raise ValueError("Enabling `parallel_compile` together with `parallel` or `simulation_mode` is not supported")
    if simulation_mode:
        from kernel_tuner.runners.simulation import SimulationRunner

        runner = SimulationRunner(kernelsource, kernel_options, device_options, iterations, observers)
    elif parallel:
        if parallel is True:
            # Number of workers not given explicitly: let ParallelRunner decide,
            # unless the chosen strategy does not support parallelism.
            num_workers = None
            if strategy_string not in _STRATEGY_PARALLEL:
                logging.warning(
                    "chosen strategy (%s) does not support parallelism, number of parallel workers set to one",
                    strategy_string,
                )
                num_workers = 1
        else:
            # Number of workers given explicitly: always honor the request.
            num_workers = parallel

        from kernel_tuner.runners.parallel import ParallelRunner
        runner = ParallelRunner(
            kernelsource, kernel_options, device_options, tuning_options, iterations, observers, num_workers=num_workers
        )
    elif parallel_compile:
        from kernel_tuner.runners.parallel_compile import ParallelCompileRunner

        num_workers = None if parallel_compile is True else parallel_compile
        runner = ParallelCompileRunner(
            kernelsource, kernel_options, device_options, iterations, observers, num_workers=num_workers
        )
    else:
        from kernel_tuner.runners.sequential import SequentialRunner

        runner = SequentialRunner(kernelsource, kernel_options, device_options, iterations, observers)

    # shut down the runner when tuning finishes, also when it raises an exception
    try:
        # the user-specified function may or may not have an optional atol argument;
        # we normalize it so that it always accepts atol.
        tuning_options.verify = util.normalize_verify_function(tuning_options.verify)

        def preprocess_cache(filepath):
            if isinstance(filepath, Path):
                filepath = str(filepath.resolve())
            if filepath[-5:] != ".json" and filepath[-8:] != ".json.gz":
                filepath += ".json"
            return filepath

        # process cache
        if cache:
            cache = preprocess_cache(cache)
            tuning_options.cachefile = cache
            tuning_options.cache = util.process_cache(cache, kernel_options, tuning_options, runner)
        else:
            tuning_options.cachefile = None
            tuning_options.cache = {}

        # create search space
        tuning_options.restrictions_unmodified = deepcopy(restrictions)
        device_info = runner.get_device_info()
        searchspace = Searchspace(
            tune_params, restrictions, device_info.max_threads, **searchspace_construction_options
        )

        restrictions = searchspace._modified_restrictions
        tuning_options.restrictions = restrictions

        if verbose:
            print(f"Searchspace has {searchspace.size} configurations after restrictions.")

        # register the times and raise an exception if the budget is exceeded
        startup_time = perf_counter() - start_overhead_time

        if time_limit is not None:
            if startup_time > time_limit:
                raise RuntimeError(
                    f"The startup time of the tuning process ({startup_time} seconds) has exceeded the time limit "
                    f"({time_limit} seconds). "
                    "Please increase the time limit or decrease the size of the search space."
                )

            time_limit -= startup_time

        if max_fevals is None or max_fevals > searchspace.size:
            logging.info(
                f"evaluation limit has been adjusted from {max_fevals} to {searchspace.size} (search space size)"
            )
            max_fevals = searchspace.size

        # Create the budget
        tuning_options["budget"] = util.TuningBudget(time_limit, max_fevals)

        # call the strategy to execute the tuning process
        results = strategy.tune(searchspace, runner, tuning_options)
        env = runner.get_environment(tuning_options)
    finally:
        runner.shutdown()

    # finished iterating over search space
    if results:  # checks if results is not empty
        if len(objective) == 1:
            objective = objective[0]
            objective_higher_is_better = objective_higher_is_better[0]
            best_config = util.get_best_config(results, objective, objective_higher_is_better)
            # add the best configuration to env
            env["best_config"] = best_config
            if not device_options.quiet:
                units = getattr(runner, "units", None)
                keys = list(tune_params.keys())
                keys += [objective]
                if metrics:
                    keys += list(metrics.keys())
                if not quiet:
                    print(f"\nBEST PERFORMING CONFIGURATION FOR OBJECTIVE {objective}:")
                    print(util.get_config_string(best_config, keys, units))
        else:
            pareto_front = util.get_pareto_results(results, objective, objective_higher_is_better)
            # add the best configuration to env
            env["best_config"] = pareto_front
            if not device_options.quiet:
                units = getattr(runner, "units", None)
                keys = list(tune_params.keys())
                keys += list(objective)
                if metrics:
                    keys += list(metrics.keys())
                if not quiet:
                    print(f"\nBEST PERFORMING CONFIGURATIONS FOR OBJECTIVES: {objective}:")
                    for best_config in pareto_front:
                        print(util.get_config_string(best_config, keys, units))
    elif not device_options.quiet:
        print("no results to report")

    if cache:
        util.close_cache(cache)

    # get the seperate timings for the benchmarking process
    overhead_time = 1000 * (perf_counter() - start_overhead_time)
    env = util.get_total_timings(results, env, overhead_time)
    return results, env


tune_kernel.__doc__ = _tune_kernel_docstring


def tune_cache(
    cachefile,
    restrictions=None,
    **kwargs,
):
    """ Simulate a tuning session based on a Kernel Tuner cache file

    See tune_kernel for full documentation of options.

    :param cachefile: filename or path to the cachefile
    :type cachefile: string or Path

    :param restrictions: search space restrictions / constraints, if not
        passed these are simply inferred from the cachefile, which may be
        much less efficient. Default: None
    :type restrictions: list of string expressions or lambdas

    """
    if isinstance(cachefile, Path):
        cachefile = str(cachefile.resolve())
    cache = util.read_cache(cachefile, open_cache=False)
    tune_args = util.infer_args_from_cache(cache)
    _restrictions = [util.infer_restrictions_from_cache(cache)]

    # Add the user provided restrictions
    if restrictions:
        if isinstance(restrictions, list):
            _restrictions.extend(restrictions)
        else:
            raise ValueError("The restrictions must be a list()")

    tune_args.update(kwargs)

    return tune_kernel(**tune_args, cache=cachefile, restrictions=_restrictions, simulation_mode=True)


_run_kernel_docstring = (
    """Compile and run a single kernel

    Compiles and runs a single kernel once, given a specific instance of the kernels tuning parameters.
    However, instead of measuring execution time run_kernel returns the output of the kernel.
    The output is returned as a list of numpy arrays that contains the state of all the kernel arguments
    after execution on the GPU.

    To summarize what this function will do for you in one call:
     * Compile the kernel according to the set of parameters passed
     * Allocate GPU memory to hold all kernel arguments
     * Move the all data to the GPU
     * Execute the kernel on the GPU
     * Copy all data from the GPU back to the host and return it as a list of Numpy arrays

    This function was added to Kernel Tuner mostly to allow easy testing for kernel correctness.
    On purpose, the interface is a lot like `tune_kernel()`.

%s

    :param params: A dictionary containing the tuning parameter names as keys
            and a single value per tuning parameter as values.
    :type params: dict( string: int )

    :returns: A list of numpy arrays, similar to the arguments passed to this
        function, containing the output after kernel execution.
    :rtype: list
"""
    % _get_docstring(_kernel_options)
    + _get_docstring(_device_options)
)


def run_kernel(
    kernel_name,
    kernel_source,
    problem_size,
    arguments,
    params,
    grid_div_x=None,
    grid_div_y=None,
    grid_div_z=None,
    lang=None,
    device=0,
    platform=0,
    smem_args=None,
    cmem_args=None,
    texmem_args=None,
    compiler=None,
    compiler_options=None,
    defines=None,
    block_size_names=None,
    quiet=False,
    log=None,
    call_function=None,
):
    if log:
        logging.basicConfig(filename=kernel_name + datetime.now().strftime("%Y%m%d-%H:%M:%S") + ".log", level=log)

    kernelsource = KernelSource(kernel_name, kernel_source, lang, defines, util.normalize_call_function(call_function))

    if lang is not None and lang.upper() == "JULIA":
        params = util.julia_list_of_pairs_to_dict(params)
        # convert scalars without explicit types to numpy scalars
        arguments = [numpy.array(a)[()] if numpy.isscalar(a) else a for a in arguments]
        grid_div_x = util.possible_julia_vector_to_list(grid_div_x)
        grid_div_y = util.possible_julia_vector_to_list(grid_div_y)
        grid_div_z = util.possible_julia_vector_to_list(grid_div_z)
    block_size_names = util.possible_julia_vector_to_list(block_size_names)
    # ensure there is always at least three names
    block_size_names = util.append_default_block_size_names(block_size_names)

    _check_user_input(kernel_name, kernelsource, arguments, block_size_names)

    # sort options into separate dicts
    opts = locals()
    kernel_options = Options([(k, opts[k]) for k in _kernel_options.keys()])
    device_options = Options([(k, opts[k]) for k in _device_options.keys()])

    # the user-specific call function may of may not have optional grid, threads and params
    # arguments. We normalize it so that it always accepts all arguments.
    kernel_options.call_function = util.normalize_call_function(kernel_options.call_function)

    # detect language and create the right device function interface
    dev = core.DeviceInterface(kernelsource, iterations=1, **device_options)

    try:
        # Preprocess GPU arguments. Require for handling `Tunable` arguments
        arguments = dev.preprocess_gpu_arguments(arguments, params)

        # move data to the GPU
        gpu_args = dev.ready_argument_list(arguments)

        instance = None
        try:
            # create kernel instance
            instance = dev.create_kernel_instance(kernelsource, kernel_options, params, False)
            if instance is None:
                raise RuntimeError("cannot create kernel instance, too many threads per block")

            # see if the kernel arguments have correct type
            util.check_argument_list(instance.name, instance.kernel_string, arguments, lang=lang)

            # compile the kernel (Generic Python kernels need the arguments to compile)
            func = dev.compile_kernel(instance, False, gpu_args)
            if func is None:
                raise RuntimeError("cannot compile kernel, too much shared memory used")

            # add shared memory arguments to compiled module
            if smem_args is not None:
                dev.copy_shared_memory_args(util.get_smem_args(smem_args, params))
            # add constant memory arguments to compiled module
            if cmem_args is not None:
                dev.copy_constant_memory_args(cmem_args)
            # add texture memory arguments to compiled module
            if texmem_args is not None:
                dev.copy_texture_memory_args(texmem_args)
        finally:
            # delete temp files
            if instance is not None:
                instance.delete_temp_files()

        # run the kernel
        if not dev.run_kernel(func, gpu_args, instance):
            raise RuntimeError("runtime error occured, too many resources requested")



        # copy data in GPU memory back to the host
        results = []
        if instance.kernel_source.lang == Language.GENERIC_PYTHON:
            for arg in gpu_args:
                if isinstance(arg, torch.Tensor):
                    results.append(arg.cpu())
                else:
                    results.append(arg)
        else:
            for i, arg in enumerate(arguments):
                if numpy.isscalar(arg):
                    results.append(arg)
                elif isinstance(arg, torch.Tensor):
                    results.append(torch.empty(arg.shape, dtype=arg.dtype, device="cpu"))
                    dev.memcpy_dtoh(results[-1], gpu_args[i])
                else:
                    # numpy.zeros_like on a wrapped Julia array is very slow (element-wise), while numpy.asarray is a
                    # zero-copy view
                    results.append(numpy.zeros_like(numpy.asarray(arg) if util.is_julia_array(arg) else arg))
                    dev.memcpy_dtoh(results[-1], gpu_args[i])
    finally:
        # undo the changes the backend made to the process, such as the current device
        dev.shutdown()

    return results


run_kernel.__doc__ = _run_kernel_docstring


def _check_user_input(kernel_name, kernelsource, arguments, block_size_names):
    # see if the kernel arguments have correct type
    kernelsource.check_argument_lists(kernel_name, arguments)

    # check for types and length of block_size_names
    util.check_block_size_names(block_size_names)


def tune_kernel_T1(
    input_filepath: Path,
    cache_filepath: Path = None,
    objective="time",
    objective_higher_is_better=False,
    simulation_mode=False,
    output_T4=True,
    iterations=7,
    device=None,
    strategy: str = None,
    strategy_options: dict = {},
) -> tuple:
    """Call the tune function with a T1 input file.

    The device, strategy and strategy_options can be overridden by passing a strategy name and options, otherwise the input file specification is used.
    """
    inputs = get_input_file(input_filepath)
    kernelspec: dict = inputs["KernelSpecification"]
    kernel_name: str = kernelspec["KernelName"]
    kernel_filepath = Path(kernelspec["KernelFile"])
    kernel_source = kernel_filepath if kernel_filepath.exists() else Path(input_filepath).parent / kernel_filepath
    kernel_source = kernel_source if kernel_source.exists() else Path(input_filepath).parent.parent / kernel_filepath
    assert kernel_source.exists(), f"KernelFile '{kernel_source}' does not exist at {kernel_source.resolve()}"
    language: str = kernelspec["Language"]
    problem_size = kernelspec["ProblemSize"]
    if device is None:
        device = kernelspec["Device"]["Name"]
    if strategy is None:
        strategy = inputs["Search"]["Name"]
        if "Attributes" in inputs["Search"]:
            for attribute in inputs["Search"]["Attributes"]:
                strategy_options[attribute["Name"]] = attribute["Value"]
    if "Budget" in inputs:
        budget = inputs["Budget"][0]
        if budget["Type"] == "ConfigurationCount":
            strategy_options["max_fevals"] = budget["BudgetValue"]
        elif budget["Type"] == "TuningDuration":
            strategy_options["time_limit"] = budget["BudgetValue"]  # both are in seconds
        else:
            raise NotImplementedError(f"Budget type in {budget} is not supported")

    # check if the strategy is a path
    if "custom_search_method_path" in strategy_options:
        # if it is a path, import the strategy from the file
        opt_path: Path = Path(strategy_options["custom_search_method_path"])
        class_name: str = strategy
        assert opt_path.exists(), (
            f"Custom search method path '{opt_path}' does not exist relative to current working directory {Path.cwd()}"
        )
        optimizer_class = import_class_from_file(opt_path, class_name)
        filter_keys = ["custom_search_method_path", "max_fevals", "time_limit", "constraint_aware"]
        adjusted_strategy_options = {k: v for k, v in strategy_options.items() if k not in filter_keys}
        optimizer_instance = optimizer_class(**adjusted_strategy_options)
        strategy = OptAlgWrapper(optimizer_instance)
        if "constraint_aware" not in strategy_options and hasattr(optimizer_instance, "constraint_aware"):
            # if the optimizer has a constraint_aware attribute, set it in the strategy options
            strategy_options["constraint_aware"] = optimizer_instance.constraint_aware

    # set the cache path
    if cache_filepath is None and "SimulationInput" in kernelspec:
        cache_filepath = Path(kernelspec["SimulationInput"])

    # get the grid divisions
    grid_divs = {}
    for grid_div in ["GridDivX", "GridDivY", "GridDivZ"]:
        grid_divs[grid_div] = None
        if grid_div in kernelspec and len(kernelspec[grid_div]) > 0:
            grid_divs[grid_div] = kernelspec[grid_div]

    # convert tuneable parameters
    tune_params = dict()
    for param in inputs["ConfigurationSpace"]["TuningParameters"]:
        tune_param = None
        if param["Type"] in ["int", "float"]:
            vals = param["Values"]
            if "list(" in vals or "range(" in vals or (vals[0] == "[" and vals[-1] == "]"):
                tune_param = eval(vals)
            else:
                tune_param = literal_eval(vals)
        if param["Type"] == "string":
            tune_param = eval(param["Values"])
        if tune_param is not None:
            tune_params[param["Name"]] = tune_param
        else:
            raise NotImplementedError(f"Conversion for this type of parameter has not yet been implemented: {param}")

    # convert restrictions
    restrictions = list()
    for res in inputs["ConfigurationSpace"]["Conditions"]:
        restriction = None
        if isinstance(res["Expression"], str):
            restriction = res["Expression"]
        if restriction is not None:
            restrictions.append(restriction)
        else:
            raise NotImplementedError(f"Conversion for this type of restriction has not yet been implemented: {res}")

    # convert arguments (must be after resolving tune_params)
    arguments = list()
    cmem_arguments = {}
    for arg in kernelspec["Arguments"]:
        argument = None
        if arg["MemoryType"] == "Vector":
            if arg["Type"] != "float":
                raise NotImplementedError(
                    f"Conversion for vector type '{arg['Type']}' has not yet been implemented: {arg}"
                )
            size = arg["Size"]
            if isinstance(size, str):
                args = tune_params.copy()
                args["ProblemSize"] = problem_size
                size = int(eval(size, args))
            if not isinstance(size, int):
                raise TypeError(f"Size should be an integer, but is {size} (type ({type(size)}, from {arg['Size']}))")
            if arg["FillType"] == "Constant":
                argument = numpy.full(size, arg["FillValue"]).astype(numpy.float32)
            elif arg["FillType"] == "Random":
                argument = numpy.random.randn(size).astype(numpy.float32)
            else:
                raise NotImplementedError(f"Conversion for fill type '{arg['FillType']}' has not yet been implemented")
        elif arg["MemoryType"] == "Scalar":
            if arg["Type"] == "float":
                argument = numpy.float32(arg["FillValue"])
            elif arg["Type"] == "int32":
                argument = numpy.int32(arg["FillValue"])
            else:
                raise NotImplementedError()
        if argument is not None:
            arguments.append(argument)
            if "MemType" in arg and arg["MemType"] == "Constant":
                cmem_arguments[arg["Name"]] = argument
        else:
            raise NotImplementedError(f"Conversion for this type of argument has not yet been implemented: {arg}")

    # tune with the converted inputs
    results, env = tune_kernel(
        kernel_name,
        kernel_source,
        problem_size,
        arguments,
        tune_params,
        device=device,
        grid_div_x=grid_divs["GridDivX"],
        grid_div_y=grid_divs["GridDivY"],
        grid_div_z=grid_divs["GridDivZ"],
        cmem_args=cmem_arguments,
        restrictions=restrictions,
        lang=language,
        cache=cache_filepath,
        simulation_mode=simulation_mode,
        quiet=True,
        verbose=False,
        iterations=iterations,
        strategy=strategy,
        strategy_options=strategy_options,
        objective=objective,
        objective_higher_is_better=objective_higher_is_better,
    )
    if output_T4:
        return get_t4_metadata(), get_t4_results(results, tune_params, objective=objective)
    return results, env


def entry_point(args=None):  #  pragma: no cover
    """Command-line interface entry point."""
    cli = ArgumentParser()
    cli.add_argument("input_file", type=str, help="The path to the input json file to execute (T1 standard)")
    cli.add_argument(
        "cache_file", type=str, help="The path to the cachefile to use (optional)", required=False, default=None
    )
    args = cli.parse_args(args)
    input_filepath_arg: str = args.input_file
    if input_filepath_arg is None or input_filepath_arg == "":
        raise ValueError("Invalid '--input_file' option. Run 'kernel_tuner -h' to read more.")
    input_filepath = Path(input_filepath_arg)
    cachefile_filepath_arg = args.cache_file
    if cachefile_filepath_arg is not None:
        cachefile_filepath_arg = Path(cachefile_filepath_arg)
    tune_kernel_T1(input_filepath, cache_filepath=cachefile_filepath_arg)
