"""Module for kernel tuner utility functions."""

import ast
import errno
import gzip
import json
import logging
import os
import re
import sys
import tempfile
import textwrap
import time
import warnings
from datetime import timedelta
from inspect import getsource, signature
from math import (
    ceil,  # noqa: F401
    floor,  # noqa: F401
)  # importing here to make available for eval in restrictions / metrics / problem size etc.
from pathlib import Path
from types import FunctionType
from typing import Union

import numpy as np
from constraint import (
    AllDifferentConstraint,
    AllEqualConstraint,
    Constraint,
    ExactSumConstraint,
    FunctionConstraint,
    InSetConstraint,
    MaxProdConstraint,
    MaxSumConstraint,
    MinProdConstraint,
    MinSumConstraint,
    NotInSetConstraint,
    SomeInSetConstraint,
    SomeNotInSetConstraint,
)

from kernel_tuner.accuracy import Tunable


def _get_cupy():
    try:
        import cupy as _cp
    except ImportError:
        return None
    return _cp


# number of special values to insert when a configuration cannot be measured


class ErrorConfig(str):
    def __str__(self):
        return self.__class__.__name__

    def __repr__(self):
        return self.__class__.__name__


class InvalidConfig(ErrorConfig):
    pass


class CompilationFailedConfig(ErrorConfig):
    pass


class RuntimeFailedConfig(ErrorConfig):
    pass


class NpEncoder(json.JSONEncoder):
    """Class we use for dumping Numpy objects to JSON."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


def get_result_cost(
    result: dict, objectives: list[str], objective_higher_is_better: list[bool], invalid_value
) -> list[float]:
    """Returns the cost of a result, taking the objective directions into account."""
    # return the highest cost for invalid results
    if "__error__" in result:
        return [invalid_value] * len(objectives)

    cost_vec = list()
    for objective, is_maximizer in zip(objectives, objective_higher_is_better):
        objective_value = result[objective]
        cost = -objective_value if is_maximizer else objective_value
        cost_vec.append(cost)

    return cost_vec


def check_result_type(r):
    """Check if the result has the right format."""
    if "__error__" in r:
        return isinstance(r["__error__"], ErrorConfig)
    return True


class TorchPlaceHolder:
    def __init__(self):
        self.Tensor = Exception  # using Exception here as a type that will never be among kernel arguments


class SkippableFailure(Exception):
    """Exception used to raise when compiling or launching a kernel fails for a reason that can be expected."""


# Part of the error message of ptxas for kernels that use too much shared memory. Backends also raise
# SkippableFailure with this message when a kernel uses too much shared memory, so that these configurations
# are recognized as skippable by DeviceInterface.compile_kernel.
SHARED_MEMORY_ERROR = "uses too much shared data"


class StopCriterionReached(Exception):
    """Exception thrown when a stop criterion has been reached."""


def is_interrupt(exception) -> bool:
    """Whether `exception`, or an exception that caused it, is an interrupt (Ctrl-C).

    With the Julia backend, Julia handles the interrupt signal, so Ctrl-C arrives as a Julia `InterruptException`,
    wrapped in a `JuliaError` by JuliaCall, and possibly re-raised as another exception by the backend.
    """
    seen = set()
    pending = [exception]
    while pending:
        exc = pending.pop()
        if exc is None or id(exc) in seen:
            continue
        seen.add(id(exc))
        if isinstance(exc, KeyboardInterrupt):
            return True
        if type(exc).__name__ == "JuliaError":
            julia_exception = repr(getattr(exc, "exception", ""))
            # an interrupt in Julia, or a KeyboardInterrupt in Python code called from Julia
            if "InterruptException" in julia_exception or "KeyboardInterrupt" in julia_exception:
                return True
        pending.extend([exc.__cause__, exc.__context__])
    return False


def raise_if_interrupt(exception):
    """Raise a `KeyboardInterrupt` if `exception` is caused by an interrupt, so that it stops tuning.

    Use this in handlers that catch any exception, as an interrupt arriving through Julia (see `is_interrupt`) would
    otherwise only make the current configuration fail.
    """
    if is_interrupt(exception):
        raise KeyboardInterrupt() from exception


try:
    import torch
except ImportError:
    torch = TorchPlaceHolder()

default_block_size_names = [
    "block_size_x",
    "block_size_y",
    "block_size_z",
]

try:
    from hip._util.types import DeviceArray
except ImportError:
    DeviceArray = Exception  # using Exception here as a type that will never be among kernel arguments


def check_argument_type(dtype, kernel_argument):
    """Check if the numpy.dtype matches the type used in the code."""
    types_map = {
        "bool": ["bool"],
        "uint8": ["uchar", "unsigned char", "uint8_t"],
        "int8": ["char", "int8_t"],
        "uint16": ["ushort", "unsigned short", "uint16_t"],
        "int16": ["short", "int16_t"],
        "uint32": ["uint", "unsigned int", "uint32_t"],
        "int32": ["int", "int32_t"],  # discrepancy between OpenCL and C here, long may be 32bits in C
        "uint64": ["ulong", "unsigned long", "uint64_t"],
        "int64": ["long", "int64_t"],
        "float16": ["half"],
        "float32": ["float"],
        "float64": ["double"],
        "complex64": ["float2"],
        "complex128": ["double2"],
    }
    if dtype in types_map:
        return any([substr in kernel_argument for substr in types_map[dtype]])
    return False  # unknown dtype. do not throw exception to still allow kernel to run.


def check_argument_list(kernel_name, kernel_string, args, lang=None):
    """Raise an exception if kernel arguments do not match host arguments."""
    if kernel_string is None:
        return

    kernel_arguments = list()
    collected_errors = list()

    # Find all kernel argument lists in the kernel string
    if lang and lang.upper() == "JULIA":
        # for Julia, multiple kernels may be specified in one file, and remove the normally included tunable parameters
        kernel_string = kernel_string.split(kernel_name)[1]
        kernel_string = kernel_name + kernel_string
        kernel_string = kernel_string.split("::Val")[0].rstrip()
    for iterator in re.finditer(kernel_name + "[ \n\t]*" + r"\(", kernel_string):
        kernel_start = iterator.end()
        # for Julia, search until the last ',' as there may be e.g. `@Const(Min)` arguments
        kernel_end = kernel_string.find(r".*(\,)" if lang and lang.upper() == "JULIA" else ")", kernel_start)
        if kernel_start != 0:
            kernel_arguments.append(kernel_string[kernel_start:kernel_end].split(","))

    # Check each set of kernel arguments
    for arguments_set, arguments in enumerate(kernel_arguments):
        # check arguments and signature lengths
        if lang and lang.upper() == "JULIA" and len(arguments) > len(args):
            # for Julia additional parameters may be passed
            continue
        collected_errors.append(list())
        if len(arguments) != len(args):
            collected_errors[arguments_set].append(
                f"Kernel ({len(arguments)}) and host argument ({len(args)}) lists do not match in size."
            )
            continue

        # skip checking for Julia, as types are commonly not specified in the kernel arguments
        if lang and lang.upper() == "JULIA":
            collected_errors.pop(arguments_set)
            continue

        # Check each argument in the kernel argument list
        for i, arg in enumerate(args):
            kernel_argument = arguments[i]
            correct, str_dtype = check_individual_arguments(i, arg, kernel_argument)
            if not correct:
                collected_errors[arguments_set].append(
                    f"Argument at position {str(i)} of dtype: {str_dtype} does not match {kernel_argument}."
                )

        if not collected_errors[arguments_set]:
            # We assume that if there is a possible list of arguments that matches with the provided one
            # it is the right one
            return

    for errors in collected_errors:
        warnings.warn(errors[0], UserWarning)


def check_individual_arguments(i, arg, kernel_argument):
    """Check whether the host argument matches the kernel argument."""
    correct = True
    cp = _get_cupy()
    cupy_ndarray = (cp.ndarray,) if cp is not None else ()

    # Handle tunable arguments
    if isinstance(arg, Tunable):
        return correct, ""

    # Handle numpy arrays and other array types
    if not isinstance(arg, (np.ndarray, np.generic, torch.Tensor, DeviceArray) + cupy_ndarray):
        if is_julia_array(arg):
            # skip for Julia, types are commonly not specified in the kernel arguments
            return correct, ""
        raise TypeError(
            f"Argument at position {i} of type: {type(arg)} should be of type "
            "np.ndarray, numpy scalar, HIP Python DeviceArray, Julia VectorValue type"
        )

    if isinstance(arg, np.ndarray) and "*" not in kernel_argument:
        correct = False

    if isinstance(arg, DeviceArray):
        str_dtype = str(np.dtype(arg.typestr))
    else:
        str_dtype = str(arg.dtype)

    if correct:
        return check_argument_type(str_dtype, kernel_argument), str_dtype

    return False, str_dtype


class Timer:
    """Measures elapsed wall-clock time."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset the timer to now."""
        self._start_ns = time.perf_counter_ns()

    def get(self) -> float:
        """Elapsed time in seconds."""
        now = time.perf_counter_ns()
        return (now - self._start_ns) * 1e-9

    def get_and_reset(self) -> float:
        """Elapsed time in seconds, then reset."""
        now = time.perf_counter_ns()
        elapsed_ns = now - self._start_ns
        self._start_ns = now
        return elapsed_ns * 1e-9

    def __str__(self) -> str:
        """Human-readable elapsed time."""
        elapsed = self.get()

        if elapsed < 1:
            result = f"{elapsed * 1e3:.2f} ms"
        elif elapsed < 60:
            result = f"{elapsed:.3f} s"
        elif elapsed < 3600:
            result = f"{elapsed / 60:.2f} min"
        else:
            result = f"{elapsed / 3600:.2f} h"
        return result


class TuningBudget:
    def __init__(self, time_limit=None, max_fevals=None):
        if time_limit is not None and not isinstance(time_limit, timedelta):
            time_limit = timedelta(seconds=time_limit)

        if max_fevals is not None and max_fevals <= 0:
            raise ValueError("max_fevals must be greater than zero")

        if time_limit is not None and time_limit <= timedelta(seconds=0):
            raise ValueError("time_limit must be greater than zero")

        self.start_timer = Timer()
        self.time_spent_extra = timedelta()
        self.time_limit = time_limit
        self.num_fevals = 0
        self.max_fevals = max_fevals

    def add_evaluations(self, n=1):
        self.num_fevals += n

    def add_time(self, seconds=0, milliseconds=0):
        self.time_spent_extra += timedelta(seconds=seconds, milliseconds=milliseconds)

    def get_time_spent(self) -> timedelta:
        seconds_passed = self.start_timer.get()
        return timedelta(seconds=seconds_passed) + self.time_spent_extra

    def get_time_remaining(self) -> timedelta:
        if self.time_limit is not None:
            return max(self.time_limit - self.get_time_spent(), timedelta(seconds=0))
        else:
            return timedelta.max

    def get_evaluations_spent(self) -> int:
        return self.num_fevals

    def get_evaluations_remaining(self) -> int:
        if self.max_fevals is not None:
            return max(self.max_fevals - self.num_fevals, 0)
        else:
            return float("inf")

    def is_done(self) -> bool:
        if self.max_fevals is not None and self.num_fevals >= self.max_fevals:
            return True

        if self.time_limit is not None and self.get_time_spent() > self.time_limit:
            return True

        return False

    def raise_exception_if_done(self):
        if self.max_fevals is not None and self.num_fevals >= self.max_fevals:
            raise StopCriterionReached(f"max_fevals ({self.max_fevals}) reached")

        if self.time_limit is not None and self.get_time_spent() > self.time_limit:
            raise StopCriterionReached("time limit exceeded")

    def get_fraction_consumed(self) -> float:
        result = 0.0

        if self.max_fevals is not None:
            result = max(result, self.num_fevals / self.max_fevals)

        if self.time_limit is not None:
            result = max(result, self.get_time_spent() / self.time_limit)

        return min(1.0, result)


def check_tune_params_list(tune_params, observers, simulation_mode=False):
    """Raise an exception if a tune parameter has a forbidden name."""
    forbidden_names = ("grid_size_x", "grid_size_y", "grid_size_z", "time")
    for name, param in tune_params.items():
        if name in forbidden_names:
            raise ValueError("Tune parameter " + name + " with value " + str(param) + " has a forbidden name!")
    if any("nvml_" in param for param in tune_params):
        from kernel_tuner.observers.nvml import NVMLObserver

        if not simulation_mode and (not observers or not any(isinstance(obs, NVMLObserver) for obs in observers)):
            raise ValueError("Tune parameters starting with nvml_ require an NVMLObserver!")


def check_block_size_names(block_size_names):
    if block_size_names is not None:
        # do some type checks for the user input
        if not isinstance(block_size_names, (list, tuple)):
            raise ValueError("block_size_names should be a list of strings!", block_size_names, type(block_size_names))
        if len(block_size_names) > 3:
            raise ValueError("block_size_names should not contain more than 3 names!", block_size_names)
        if not all([isinstance(name, "".__class__) for name in block_size_names]):
            raise ValueError(
                "block_size_names should contain only strings!",
                block_size_names,
                [type(name) for name in block_size_names],
            )


def append_default_block_size_names(block_size_names):
    """Returns the block size names as a new list, padded with the default names to at least three names.

    Any sequence is accepted (e.g. a tuple, or a Julia vector), and the one passed in is not modified.
    """
    if block_size_names is None:
        return None
    block_size_names = list(block_size_names)
    return block_size_names + default_block_size_names[len(block_size_names) :]


def check_block_size_params_names_list(block_size_names, tune_params, warn_if_unused=True):
    """Check the names of the tunable parameters that set the thread block dimensions, and return these names.

    Warns when block size names are not tunable parameters, and, if warn_if_unused, when no tunable parameter sets
    the thread block dimensions. Returns the block size names, the default names in the case used by tune_params.
    """
    if block_size_names is not None:
        for name in block_size_names:
            if name not in tune_params.keys():
                warnings.warn(
                    "Block size name " + name + " is not specified in the tunable parameters list!", UserWarning
                )
    else:  # if default block size names are used
        if not any([k.lower() in default_block_size_names for k in tune_params.keys()]):
            if warn_if_unused:
                warnings.warn(
                    "None of the tunable parameters specify thread block dimensions!",
                    UserWarning,
                )
        else:
            # check for alternative case spelling of defaults such as BLOCK_SIZE_X or block_Size_X etc
            result = []
            for k in tune_params.keys():
                if k.lower() in default_block_size_names and k not in default_block_size_names:
                    result.append(k)
            # ensure order of block_size_names is correct regardless of case used
            block_size_names = sorted(result, key=str.casefold)

    return block_size_names


def check_restriction(restrict, params: dict) -> bool:
    """Check whether a configuration meets a search space restriction."""
    # if it's a function python-constraint it can be called directly
    if isinstance(restrict, FunctionConstraint):
        return restrict._func(*params.values())
    # if it's a python-constraint, convert to function and execute
    elif isinstance(restrict, Constraint):
        restrict = convert_constraint_restriction(restrict)
        return restrict(list(params.values()))
    # if it's a string, fill in the parameters and evaluate
    elif isinstance(restrict, str):
        return eval(replace_param_occurrences(restrict, params))
    # if it's a function, call it
    elif callable(restrict):
        return restrict(**params)
    # if it's a tuple, use only the parameters in the second argument to call the restriction
    elif (
        isinstance(restrict, tuple)
        and (len(restrict) == 2 or len(restrict) == 3)
        and callable(restrict[0])
        and isinstance(restrict[1], (list, tuple))
    ):
        # unpack the tuple
        if len(restrict) == 2:
            restrict, selected_params = restrict
        else:
            restrict, selected_params, source = restrict
        # look up the selected parameters and their value
        selected_params = dict((key, params[key]) for key in selected_params)
        # call the restriction
        if isinstance(restrict, Constraint):
            restrict = convert_constraint_restriction(restrict)
            return restrict(list(selected_params.values()))
        else:
            return restrict(**selected_params)
    # otherwise, raise an error
    else:
        raise ValueError(f"Unknown restriction type {type(restrict)} ({restrict})")


def check_restrictions(restrictions, params: dict, verbose: bool) -> bool:
    """Check whether a configuration meets the search space restrictions."""
    if callable(restrictions):
        valid = restrictions(params)
        if not valid and verbose is True:
            print(f"skipping config {get_instance_string(params)}, reason: config fails restriction")
        return valid
    valid = True
    for restrict in restrictions:
        # Check the type of each restriction and validate accordingly. Re-implement as a switch when Python >= 3.10.
        try:
            valid = check_restriction(restrict, params)
            if not valid:
                break
        except ZeroDivisionError:
            logging.debug(f"Restriction {restrict} with configuration {get_instance_string(params)} divides by zero.")
    if not valid and verbose is True:
        print(f"skipping config {get_instance_string(params)}, reason: config fails restriction {restrict}")
    return valid


def convert_constraint_restriction(restrict: Constraint):
    """Convert the python-constraint to a function for backwards compatibility."""
    if isinstance(restrict, FunctionConstraint):

        def f_restrict(p):
            return restrict._func(*p)

    elif isinstance(restrict, AllDifferentConstraint):

        def f_restrict(p):
            return len(set(p)) == len(p)

    elif isinstance(restrict, AllEqualConstraint):

        def f_restrict(p):
            return all(x == p[0] for x in p)

    elif isinstance(restrict, MaxProdConstraint):

        def f_restrict(p):
            return np.prod(p) <= restrict._maxprod

    elif isinstance(restrict, MinProdConstraint):

        def f_restrict(p):
            return np.prod(p) >= restrict._minprod

    elif isinstance(restrict, MaxSumConstraint):

        def f_restrict(p):
            return sum(p) <= restrict._maxsum

    elif isinstance(restrict, ExactSumConstraint):

        def f_restrict(p):
            return sum(p) == restrict._exactsum

    elif isinstance(restrict, MinSumConstraint):

        def f_restrict(p):
            return sum(p) >= restrict._minsum

    elif isinstance(restrict, (InSetConstraint, NotInSetConstraint, SomeInSetConstraint, SomeNotInSetConstraint)):
        raise NotImplementedError(
            f"Restriction of the type {type(restrict)} is explicitly not supported in backwards compatibility mode, because the behaviour is too complex. Please rewrite this constraint to a function to use it with this algorithm."
        )
    else:
        raise TypeError(f"Unrecognized restriction {restrict}")
    return f_restrict


def check_thread_block_dimensions(params, max_threads, block_size_names=None):
    """Check on maximum thread block dimensions."""
    dims = get_thread_block_dimensions(params, block_size_names)
    return np.prod(dims) <= max_threads


def config_valid(config, tuning_options, max_threads):
    """Combines restrictions and a check on the max thread block dimension to check config validity."""
    legal = True
    params = dict(zip(tuning_options.tune_params.keys(), config))
    if tuning_options.restrictions:
        legal = check_restrictions(tuning_options.restrictions, params, False)
        if not legal:
            return False
    block_size_names = tuning_options.get("block_size_names", None)
    valid_thread_block_dimensions = check_thread_block_dimensions(params, max_threads, block_size_names)
    return valid_thread_block_dimensions


def delete_temp_file(filename):
    """Delete a temporary file, don't complain if no longer exists."""
    try:
        os.remove(filename)
    except OSError as e:
        if e.errno != errno.ENOENT:
            raise e


def get_best_config(results, objective, objective_higher_is_better=False):
    """Returns the best configuration from a list of results according to some objective."""
    func = max if objective_higher_is_better else min
    ignore_val = sys.float_info.max if not objective_higher_is_better else -sys.float_info.max
    best_config = func(
        results,
        key=lambda x: x[objective] if "__error__" not in x and isinstance(x[objective], float) else ignore_val,
    )
    return best_config


def get_pareto_results(
    results: list[dict], objectives: list[str], objective_higher_is_better: list[bool], mark_optima=True
):
    from pymoo.util.nds.non_dominated_sorting import find_non_dominated

    assert isinstance(results, list)
    assert isinstance(objectives, list)

    n_rows = len(results)
    n_cols = len(objectives)
    Y = np.empty((n_rows, n_cols), dtype=float)
    for row_idx, result in enumerate(results):
        if "__error__" in result:
            Y[row_idx, :] = sys.float_info.max
            continue
        for col_idx, (objective_name, higher_is_better) in enumerate(zip(objectives, objective_higher_is_better)):
            y = result[objective_name]
            # negate for maximizers to optimize through minimization
            Y[row_idx, col_idx] = -y if higher_is_better else y

    pf_indices = find_non_dominated(Y)
    pf = [results[idx] for idx in pf_indices]
    if mark_optima:
        for p in pf:
            p["optimal"] = True
    return pf


# specifies for a number of pre-defined objectives whether
# the objective should be minimized or maximized (boolean value denotes higher is better)
objective_default_map = {
    "time": False,
    "energy": False,
    "fitness": True,
    "cost": False,
    "loss": False,
    "GFLOP/s": True,
    "TFLOP/s": True,
    "GB/s": True,
    "TB/s": True,
    "GFLOPS/W": True,
    "TFLOPS/W": True,
    "GFLOP/J": True,
    "TFLOP/J": True,
}


def get_objective_defaults(objective, objective_higher_is_better):
    """Use time as default objective and infer objective_higher_is_better for known objectives."""
    objective = objective or "time"
    if objective_higher_is_better is None:
        if objective in objective_default_map:
            objective_higher_is_better = objective_default_map[objective]
        else:
            raise ValueError(f"Please specify objective_higher_is_better for objective {objective}")
    return objective, objective_higher_is_better


def get_config_string(params, keys=None, units=None):
    """Return a compact string representation of a measurement."""

    def compact_number(v):
        if isinstance(v, float):
            return "{:.3f}".format(round(v, 3))
        else:
            return str(v)

    compact_str_items = []
    if not keys:
        keys = params.keys()
    # first make a list of compact strings for each parameter
    for k, v in params.items():
        if k in keys:
            unit = ""
            # check if units not None not enough, units could be mocked which causes errors
            if isinstance(units, dict) and not isinstance(v, ErrorConfig):
                unit = units.get(k, "")
            compact_str_items.append(k + "=" + compact_number(v) + unit)
    # and finally join them
    compact_str = ", ".join(compact_str_items)
    return compact_str


def get_grid_dimensions(current_problem_size, params, grid_div, block_size_names):
    """Compute grid dims based on problem sizes and listed grid divisors."""
    divisors = get_grid_divisors(params, grid_div, block_size_names)
    return tuple(int(np.ceil(float(current_problem_size[i]) / float(d))) for i, d in enumerate(divisors))


def get_grid_divisors(params, grid_div, block_size_names):
    """Compute the grid divisor per dimension from the listed grid divisors (by default the block size)."""

    def get_dimension_divisor(divisor, default, params):
        divisor_num = 1

        if divisor is None:
            divisor_num = params.get(default, 1)
        elif isinstance(divisor, int):
            divisor_num = divisor
        elif callable(divisor):
            divisor_num = divisor(params)
        elif isinstance(divisor, str):
            divisor_num = int(eval(replace_param_occurrences(divisor, params)))
        elif np.iterable(divisor):
            for div in divisor:
                divisor_num *= get_dimension_divisor(div, 1, params)
        else:
            raise ValueError(
                "Error: unrecognized type in grid divisor list, should be any of int, str, callable, or iterable"
            )

        return divisor_num

    return [get_dimension_divisor(d, block_size_names[i], params) for i, d in enumerate(grid_div)]


def get_ndrange(problem_size, grid_div, params, block_size_names=None):
    """Compute the number of work items per dimension that the problem needs, as KernelAbstractions' ``ndrange``.

    Without a grid divisor this is the problem size, as when launching a KernelAbstractions kernel yourself. With a grid
    divisor, it is the problem size times the block size divided by the grid divisor, rounded up, in as many
    workgroups as the grid: e.g. the problem size divided by the work per thread for a divisor of the block size times
    the work per thread. Kernel Tuner launches whole thread blocks (grid times block size work items), whereas
    KernelAbstractions skips the work items beyond the ndrange.
    """
    threads = get_thread_block_dimensions(params, block_size_names)
    current_problem_size = get_problem_size(problem_size, params)
    divisors = get_grid_divisors(params, grid_div, block_size_names)
    grid = get_grid_dimensions(current_problem_size, params, grid_div, block_size_names)
    ndrange = []
    for size, div, divisor, block, blocks in zip(current_problem_size, grid_div, divisors, threads, grid):
        if div is None:
            # the default divisor is the block size, or 1 if it is not a tunable parameter (Kernel Tuner then
            # launches as many thread blocks as the problem size): either way, the work items are the problem size
            ndrange.append(int(size))
            continue
        items = int(np.ceil(float(size) * float(block) / float(divisor)))
        # same number of workgroups as the grid, also if rounding errors would make it differ
        ndrange.append(min(max(items, (blocks - 1) * block + 1), blocks * block))
    return tuple(ndrange)


def get_instance_string(params):
    """Combine the parameters to a string mostly used for debug output use of dict is advised."""
    return "_".join([str(i) for i in params.values()])


def get_interval(a: list):
    """Checks if an array can be an interval. Returns (start, end, step) if interval, otherwise None."""
    if len(a) < 3:
        return None
    if not all(isinstance(e, (int, float)) for e in a):
        return None
    a_min = min(a)
    a_max = max(a)
    if len(a) <= 2:
        return (a_min, a_max, a_max - a_min)
    # determine the first step size
    step = a[1] - a_min
    # for each element, the step size should be equal to the first step
    for i, e in enumerate(a):
        if e - a[i - 1] != step:
            return None
    result = (a_min, a_max, step)
    if not all(isinstance(e, (int, float)) for e in result):
        return None
    return result


def get_kernel_string(kernel_source, params=None):
    """Retrieve the kernel source and return as a string.

    This function processes the passed kernel_source argument, which could be
    a function, a string with a filename, or just a string with code already.

    If kernel_source is a function, the function is called with instance
    parameters in 'params' as the only argument.

    If kernel_source looks like filename, the file is read in, but if
    the file does not exist, it is assumed that the string is not a filename
    after all.

    :param kernel_source: One of the sources for the kernel, could be a
        function that generates the kernel code, a string or Path containing a
        filename that points to the kernel source, or just a string that
        contains the code.
    :type kernel_source: string or callable

    :param params: Dictionary containing the tunable parameters for this specific
        kernel instance, only needed when kernel_source is a generator.
    :type param: dict

    :returns: A string containing the kernel code.
    :rtype: string
    """
    # logging.debug('get_kernel_string called with %s', str(kernel_source))
    logging.debug("get_kernel_string called")

    kernel_string = None
    if callable(kernel_source):
        kernel_string = kernel_source(params)
    elif isinstance(kernel_source, Path):
        kernel_string = read_file(kernel_source)
    elif isinstance(kernel_source, str):
        if looks_like_a_filename(kernel_source):
            with open(kernel_source, "r") as f:
                kernel_string = f.read()
        else:
            kernel_string = kernel_source
    else:
        raise TypeError("Error kernel_source is not a string nor a callable function")
    return kernel_string


def get_kernel_ast(kernel_name, filepath):
    """Util function for Generic Python Backend that returns the kernel function as AST.

    :param kernel_name: name of the kernel (as passed by the user)
    :type kernel_name: string

    :param filepath: the path to the file where the kernel lives (passed by the user as kernel_source)
    :type filepath: string or Path containing a filename that points to the kernel source

    :returns: ast.FunctionDef node in case the kernel is a function or a tuple
        (ast.ClassDef node, ast.FunctionDef node) in case the kernel is represented as the __call__ function
        of a class (for Tilus support).
    """
    if not isinstance(filepath, (str, Path)):
        raise TypeError(f"kernel_source should be a path to a file, got {type(filepath)}")
    if not Path(filepath).is_file():
        raise FileNotFoundError(f"Kernel source file {filepath} not found")

    source = read_file(filepath)
    tree = ast.parse(source, filename=str(filepath))

    # ast.walk is breadth-first, so top-level definitions are found before nested ones
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == kernel_name:
            # Function based kernels
            return node
        if isinstance(node, ast.ClassDef) and node.name == kernel_name:
            # Class based kernels, the kernel is the __call__ function of the class
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == "__call__":
                    return (node, member)
            raise ValueError(f"No __call__ function found inside class {kernel_name} in {filepath}")

    raise ValueError(f"Kernel {kernel_name} not found in {filepath}")


def get_arg_names(func_node: ast.FunctionDef):
    """
    Util to get the argument names from a Python AST function definition. This is needed to check
    if there are any tunable parameters in the function signature.
    """
    args = func_node.args
    names = []

    names += [arg.arg for arg in args.args]
    names += [arg.arg for arg in args.posonlyargs]
    names += [arg.arg for arg in args.kwonlyargs]

    # *args
    if args.vararg:
        names.append(args.vararg.arg)

    # **kwargs
    if args.kwarg:
        names.append(args.kwarg.arg)

    # Remove self for classes.
    if 'self' in names:
        names.remove('self')

    return names


def get_problem_size(problem_size, params):
    """Compute current problem size."""
    if callable(problem_size):
        problem_size = problem_size(params)
    if isinstance(problem_size, (str, int, np.integer)):
        problem_size = (problem_size,)
    current_problem_size = [1, 1, 1]
    for i, s in enumerate(problem_size):
        if isinstance(s, str):
            current_problem_size[i] = int(eval(replace_param_occurrences(s, params)))
        elif isinstance(s, (int, np.integer)):
            current_problem_size[i] = s
        else:
            raise TypeError("Error: problem_size should only contain strings or integers")
    return current_problem_size


def get_smem_args(smem_args, params):
    """Return a dict with kernel instance specific size."""
    result = smem_args.copy()
    if "size" in result:
        size = result["size"]
        if callable(size):
            size = size(params)
        elif isinstance(size, str):
            size = replace_param_occurrences(size, params)
            size = int(eval(size))
        result["size"] = size
    return result


def get_temp_filename(suffix=None):
    """Return a string in the form of temp_X, where X is a large integer."""
    tmp_file = tempfile.mkstemp(suffix=suffix, prefix="temp_", dir=os.getcwd())
    os.close(tmp_file[0])
    return tmp_file[1]


def get_thread_block_dimensions(params, block_size_names=None):
    """Thread block size from tuning params, currently using convention."""
    if not block_size_names:
        block_size_names = default_block_size_names

    block_size_x = params.get(block_size_names[0], 256)
    block_size_y = params.get(block_size_names[1], 1)
    block_size_z = params.get(block_size_names[2], 1)
    return (int(block_size_x), int(block_size_y), int(block_size_z))


def copy_without_benchmark_timings(result: dict) -> dict:
    """Returns a new dict where all the timing information related
    to benchmarking a single configurations have been disable.
    """
    result = dict(result)  # Copy
    result["compile_time"] = 0
    result["verification_time"] = 0
    result["benchmark_time"] = 0
    return result


def get_total_timings(results, env, overhead_time):
    """Sum all timings and put their totals in the env."""
    total_framework_time = 0
    total_strategy_time = 0
    total_compile_time = 0
    total_verification_time = 0
    total_benchmark_time = 0
    if results:
        for result in results:
            if (
                "framework_time" not in result
                or "benchmark_time" not in result
                or "strategy_time" not in result
                or "compile_time" not in result
                or "verification_time" not in result
            ):
                # warnings.warn("No detailed timings in results")
                return env
            total_framework_time += result["framework_time"]
            total_strategy_time += result["strategy_time"]
            total_compile_time += result["compile_time"]
            total_verification_time += result["verification_time"]
            total_benchmark_time += result["benchmark_time"]

    # add the separate time values to the environment dict
    env["total_framework_time"] = total_framework_time
    env["total_strategy_time"] = total_strategy_time
    env["total_compile_time"] = total_compile_time
    env["total_verification_time"] = total_verification_time
    env["total_benchmark_time"] = total_benchmark_time
    if "simulated_time" in env:
        overhead_time += env["simulated_time"]
    env["overhead_time"] = overhead_time - (
        total_framework_time + total_strategy_time + total_compile_time + total_verification_time + total_benchmark_time
    )
    return env


def print_config(config, tuning_options, runner):
    """Print the configuration string with tunable parameters and benchmark results."""
    print_config_output(tuning_options, config, runner.quiet, runner.units)


def print_config_output(tuning_options, params, quiet, units):
    """Print the configuration string with tunable parameters and benchmark results."""
    objectives = list(tuning_options.get('objectives', []))
    if tuning_options.get('objective', None) is not None:
        if isinstance(tuning_options.objective, list):
            for obj in tuning_options.objective:
                if obj not in objectives:
                    objectives.append(obj)
        else:
            if tuning_options.objective not in objectives:
                objectives.append(tuning_options.objective)
    if "time" not in objectives:
        objectives.append("time")
    print_keys = list(tuning_options.tune_params.keys()) + objectives
    if tuning_options.get('metrics', dict()):
        print_keys += [k for k in tuning_options.metrics.keys() if k not in print_keys]
    output_string = get_config_string(params, print_keys, units)
    if not quiet:
        print(output_string)


def process_metrics(params, metrics):
    """Process user-defined metrics for derived benchmark results.

    Metrics must be a dictionary to support composable metrics. The dictionary keys describe
    the name given to this user-defined metric and will be used as the key in the results dictionaries
    return by Kernel Tuner. The values describe how to calculate the user-defined metric, using either a
    string expression in which the tunable parameters and benchmark results can be used as variables, or
    as a function that accepts a dictionary as argument.

    Example:
    metrics = dict()
    metrics["x"] = "10000 / time"
    metrics["x2"] = "x*x"

    Note that the values in the metric dictionary can also be functions that accept params as argument.


    Example:
    metrics = dict()
    metrics["GFLOP/s"] = lambda p : 10000 / p["time"]

    :param params: A dictionary with tunable parameters and benchmark results.
    :type params: dict

    :param metrics: A dictionary with user-defined metrics that can be used to create derived benchmark results.
    :type metrics: dict

    :returns: An updated params dictionary with the derived metrics inserted along with the benchmark results.
    :rtype: dict

    """
    if metrics is not None:
        if not isinstance(metrics, dict):
            raise ValueError("metrics should be a dictionary to preserve order and support composability")
        for k, v in metrics.items():
            if isinstance(v, str):
                value = eval(replace_param_occurrences(v, params))
            elif callable(v):
                value = v(params)
            else:
                raise ValueError("metric dicts values should be strings or callable")
            # We overwrite any existing values for the given key
            params[k] = value
    return params


def looks_like_a_filename(kernel_source):
    """Attempt to detect whether source code or a filename was passed."""
    logging.debug("looks_like_a_filename called")
    result = False
    if isinstance(kernel_source, str):
        result = True
        # test if not too long
        if len(kernel_source) > 250:
            result = False
        # test if not contains special characters
        for c in "();{}\\":
            if c in kernel_source:
                result = False
        # just a safeguard for stuff that looks like code
        for s in ["__global__ ", "__kernel ", "void ", "float "]:
            if s in kernel_source:
                result = False
        # string must contain substring ".c", ".opencl", ".F", ".jl"
        result = result and any([s in kernel_source for s in (".c", ".opencl", ".F", ".jl")])
    logging.debug("kernel_source is a filename: %s" % str(result))
    return result


def prepare_kernel_string(kernel_name, kernel_string, params, grid, threads, block_size_names, lang, defines):
    """Prepare kernel string for compilation.

    Prepends the kernel with a series of C preprocessor defines specific
    to this kernel instance:

     * the thread block dimensions
     * the grid dimensions
     * tunable parameters

    :param kernel_name: Name of the kernel.
    :type kernel_name: string

    :param kernel_string: One of the source files of the kernel as a string containing code.
    :type kernel_string: string

    :param params: A dictionary containing the tunable parameters specific to this instance.
    :type params: dict

    :param grid: A tuple with the grid dimensions for this specific instance.
    :type grid: tuple(x,y,z)

    :param threads: A tuple with the thread block dimensions for this specific instance.
    :type threads: tuple(x,y,z)

    :param block_size_names: A tuple with the names of the thread block dimensions used
        in the code. By default this is ["block_size_x", ...], but the user
        may supply different names if they prefer.
    :type block_size_names: tuple(string)

    :param defines: A dict that describes the variables that should be defined as
        preprocessor macros. Each keys should be the variable names and each value
        is either a string or a function that returns a string. If `None`, each
        tunable parameter is defined as preprocessor macro instead.
    :type defines: dict or None

    :returns: A string containing the source code made specific to this kernel instance.
    :rtype: string

    """
    logging.debug("prepare_kernel_string called for %s", kernel_name)

    kernel_prefix = ""

    # If `defines` is `None`, the default behavior is to define the following variables:
    #  * grid_size_x, grid_size_y, grid_size_z
    #  * block_size_x, block_size_y, block_size_z
    #  * each tunable parameter
    #  * kernel_tuner=1
    if defines is None:
        defines = dict()

        grid_dim_names = ["grid_size_x", "grid_size_y", "grid_size_z"]
        for i, g in enumerate(grid):
            defines[grid_dim_names[i]] = g

        for i, g in enumerate(threads):
            defines[block_size_names[i]] = g

        for k, v in params.items():
            defines[k] = v

        defines["kernel_tuner"] = 1

    for k, v in defines.items():
        if callable(v):
            v = v(params)
        elif isinstance(v, str):
            v = replace_param_occurrences(v, params)

        if not k.isidentifier():
            raise ValueError(f"name is not a valid identifier: {k}")

        # Escape newline characters
        v = str(v)
        v = v.replace("\n", "\\\n")

        if "loop_unroll_factor" in k and lang in ("CUDA", "HIP"):
            # this handles the special case that in CUDA/HIP
            # pragma unroll loop_unroll_factor, loop_unroll_factor should be a constant integer expression
            # in OpenCL this isn't the case and we can just insert "#define loop_unroll_factor N"
            # using 0 to disable specifying a loop unrolling factor for this loop
            if v == "0":
                kernel_string = re.sub(r"\n\s*#pragma\s+unroll\s+" + k, "\n", kernel_string)  # + r"[^\S]*"
            else:
                kernel_prefix += f"constexpr int {k} = {v};\n"
        elif lang.upper() == "JULIA":
            # kernel_prefix += f"const {k} = {v}\n"
            # in Julia, we can't redefine constants like this, so we skip it and give it as arguments on the kernel launch
            pass
        else:
            kernel_prefix += f"#define {k} {v}\n"

    # since we insert defines above the original kernel code, the line numbers will be incorrect
    # the following preprocessor directive informs the compiler that lines should be counted from 1
    if lang.upper() == "JULIA":
        kernel_prefix += "\n"
    elif kernel_prefix:
        kernel_prefix += "#line 1\n"

    # Also replace parameter occurrences inside the kernel name
    name = replace_param_occurrences(kernel_name, params)

    return name, kernel_prefix + kernel_string


def read_file(filename):
    """Return the contents of the file named filename or None if file not found."""
    if isinstance(filename, Path):
        with filename.open() as f:
            return f.read()
    elif os.path.isfile(filename):
        with open(filename, "r") as f:
            return f.read()


def replace_param_occurrences(string: str, params: dict):
    """Replace occurrences of the tuning params with their current value."""
    result = ""

    # Split on tokens and replace a token if it is a key in `params`.
    for part in re.split("([a-zA-Z0-9_]+)", string):
        if part in params:
            result += str(params[part])
        else:
            result += part

    return result


def setup_block_and_grid(problem_size, grid_div, params, block_size_names=None):
    """Compute problem size, thread block and grid dimensions for this kernel."""
    threads = get_thread_block_dimensions(params, block_size_names)
    current_problem_size = get_problem_size(problem_size, params)
    grid = get_grid_dimensions(current_problem_size, params, grid_div, block_size_names)
    return threads, grid


def write_file(filename, string):
    """Dump the contents of string to a file called filename."""
    # ugly fix, hopefully we can find a better one
    if sys.version_info[0] >= 3:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(string)
    else:
        with open(filename, "w") as f:
            f.write(string.encode("utf-8"))


def normalize_verify_function(v):
    """Normalize a user-specified verify function.

    The user-specified function has two required positional arguments (answer, result_host),
    and an optional keyword (or keyword-only) argument atol. We normalize it to always accept
    an atol keyword argument.

    Undefined behaviour if the passed function does not match the required signatures.
    """

    # python 3.3+
    def has_kw_argument(func, name):
        sig = signature(func)
        return name in sig.parameters

    if v is None:
        return None

    if has_kw_argument(v, "atol"):
        return v
    return lambda answer, result_host, atol: v(answer, result_host)


class _NormalizedCallFunction:
    """Call function that accepts grid, threads, params and launch, and passes only the ones the user function takes.

    This is a class instead of a closure, so that it can be pickled to compile kernels in worker processes.
    """

    def __init__(self, function, optional_args, takes_launch=False):
        self.function = function
        self.optional_args = optional_args
        self.takes_launch = takes_launch

    def __call__(self, kernel_function, args, kwargs, grid, threads, params, launch=None):
        optional = {"grid": grid, "threads": threads, "params": params}
        launch_kwargs = {"launch": launch} if self.takes_launch else {}
        return self.function(
            kernel_function, args, kwargs, *(optional[name] for name in self.optional_args), **launch_kwargs
        )


def normalize_call_function(v):
    """Normalize a user-specified call function for language Generic Python.

    The user-specified function has three required positional arguments (kernel_function,
    args, kwargs), and three optional arguments: grid, threads and params. The optional
    arguments should appear in that order. The function can also take the argument launch,
    which should default to None, see :mod:`kernel_tuner.utils.call_functions`. We normalize
    the function so that it always accepts grid, threads, params, and launch.

    Undefined behaviour if the passed function does not match the required signatures.
    """
    if v is None or isinstance(v, _NormalizedCallFunction):
        return v

    parameters = signature(v).parameters
    optional_args = []
    for name in ("grid", "threads", "params"):
        if name not in parameters:
            break
        optional_args.append(name)
    takes_launch = "launch" in parameters
    if len(optional_args) == 3 and takes_launch:
        return v
    return _NormalizedCallFunction(v, tuple(optional_args), takes_launch)


def parse_restrictions(
    restrictions: list[str], tune_params: dict, monolithic=False, format=None
) -> list[tuple[Union[Constraint, str], list[str]]]:
    """Parses restrictions from a list of strings into compilable functions and constraints, or a single compilable function (if monolithic is True). Returns a list of tuples of (strings or constraints) and parameters."""
    # rewrite the restrictions so variables are singled out
    regex_match_variable = r"([a-zA-Z_$][a-zA-Z_$0-9]*)"

    def replace_params(match_object):
        key = match_object.group(1)
        if key in tune_params and format != "pyatf":
            param = str(key)
            return "params[params_index['" + param + "']]"
        else:
            return key

    def replace_params_split(match_object):
        # careful: has side-effect of adding to set `params_used`
        key = match_object.group(1)
        if key in tune_params:
            param = str(key)
            params_used.add(param)
            return param
        else:
            return key

    # remove functionally duplicate restrictions (preserves order and whitespace)
    if all(isinstance(r, str) for r in restrictions):
        # clean the restriction strings to functional equivalence
        restrictions_cleaned = [r.replace(" ", "") for r in restrictions]
        restrictions_cleaned_unique = list(dict.fromkeys(restrictions_cleaned))  # dict preserves order
        # get the indices of the unique restrictions, use these to build a new list of restrictions
        restrictions_unique_indices = [restrictions_cleaned.index(r) for r in restrictions_cleaned_unique]
        restrictions = [restrictions[i] for i in restrictions_unique_indices]

    # create the parsed restrictions
    if monolithic is False:
        # split into functions that only take their relevant parameters
        parsed_restrictions = list()
        for res in restrictions:
            params_used: set[str] = set()
            parsed_restriction = re.sub(regex_match_variable, replace_params_split, res).strip()
            params_used = list(params_used)
            finalized_constraint = None
            # we must turn it into a general function
            if format is not None and format.lower() == "pyatf":
                finalized_constraint = parsed_restriction
            else:
                finalized_constraint = f"def r({', '.join(params_used)}): return {parsed_restriction} \n"
            parsed_restrictions.append((finalized_constraint, params_used))

        # if pyATF, restrictions that are set on the same parameter must be combined into one
        if format is not None and format.lower() == "pyatf":
            res_dict = dict()
            registered_params = list()
            registered_restrictions = list()
            parsed_restrictions_pyatf = list()
            for param in tune_params.keys():
                registered_params.append(param)
                for index, (res, params) in enumerate(parsed_restrictions):
                    if index in registered_restrictions:
                        continue
                    if all(p in registered_params for p in params):
                        if param not in res_dict:
                            res_dict[param] = (list(), list())
                        res_dict[param][0].append(res)
                        res_dict[param][1].extend(params)
                        registered_restrictions.append(index)
            # combine multiple restrictions into one
            for res_tuple in res_dict.values():
                res, params_used = res_tuple
                params_used = list(
                    dict.fromkeys(params_used)
                )  # param_used should only contain unique, dict preserves order
                parsed_restrictions_pyatf.append(
                    (f"def r({', '.join(params_used)}): return ({') and ('.join(res)}) \n", params_used)
                )
            parsed_restrictions = parsed_restrictions_pyatf
    else:
        # create one monolithic function
        parsed_restrictions = ") and (".join(
            [re.sub(regex_match_variable, replace_params, res) for res in restrictions]
        )

        # tidy up the code by removing the last suffix and unnecessary spaces
        parsed_restrictions = "(" + parsed_restrictions.strip() + ")"
        parsed_restrictions = " ".join(parsed_restrictions.split())

        # provide a mapping of the parameter names to the index in the tuple received
        params_index = dict(zip(tune_params.keys(), range(len(tune_params.keys()))))

        if format == "pyatf":
            parsed_restrictions = [
                (
                    f"def restrictions({', '.join(params_index.keys())}): return {parsed_restrictions} \n",
                    list(tune_params.keys()),
                )
            ]
        else:
            parsed_restrictions = [
                (
                    f"def restrictions(*params): params_index = {params_index}; return {parsed_restrictions} \n",
                    list(tune_params.keys()),
                )
            ]

    return parsed_restrictions


def get_all_lambda_asts(func):
    """Extracts the AST nodes of all lambda functions defined on the same line as func.

    Args:
        func: A lambda function object.

    Returns:
        A list of all ast.Lambda node objects on the line where func is defined.

    Raises:
        ValueError: If the source can't be retrieved or no lambda is found.
    """
    res = []
    try:
        source = getsource(func)
        source = textwrap.dedent(source).strip()
        parsed = ast.parse(source)

        # Find the Lambda node
        for node in ast.walk(parsed):
            if isinstance(node, ast.Lambda):
                res.append(node)
        if not res:
            raise ValueError(f"No lambda node found in the source {source}.")
    except SyntaxError:
        """Ignore syntax errors on the lambda"""
        return res
    except OSError:
        raise ValueError("Could not retrieve source. Is this defined interactively or dynamically?")
    return res


class ConstraintLambdaTransformer(ast.NodeTransformer):
    """Replaces any `NAME['string']` subscript with just `'string'`, if `NAME`
    matches the lambda argument name.
    """

    def __init__(self, dict_arg_name):
        self.dict_arg_name = dict_arg_name

    def visit_Subscript(self, node):
        # We only replace subscript expressions of the form <dict_arg_name>['some_string']
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == self.dict_arg_name
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            # Replace `dict_arg_name['some_key']` with the string used as key
            return ast.Name(node.slice.value)
        return self.generic_visit(node)


def unparse_constraint_lambda(lambda_ast):
    """Parse the lambda function to replace accesses to tunable parameter dict
    Returns string body of the rewritten lambda function
    """
    args = lambda_ast.args
    body = lambda_ast.args

    # Kernel Tuner only allows constraint lambdas with a single argument
    arg = args.args[0].arg

    # Create transformer that replaces accesses to tunable parameter dict
    # with simply the name of the tunable parameter
    transformer = ConstraintLambdaTransformer(arg)
    new_lambda_ast = transformer.visit(lambda_ast)

    rewritten_lambda_body_as_string = ast.unparse(new_lambda_ast.body).strip()

    return rewritten_lambda_body_as_string


def convert_constraint_lambdas(restrictions):
    """Extract and convert all constraint lambdas from the restrictions"""
    res = []
    for c in restrictions:
        if isinstance(c, (str, Constraint)):
            res.append(c)
        if callable(c) and not isinstance(c, Constraint):
            try:
                lambda_asts = get_all_lambda_asts(c)
            except ValueError:
                res.append(c)  # it's just a plain function, not a lambda
                continue

            for lambda_ast in lambda_asts:
                new_c = unparse_constraint_lambda(lambda_ast)
                res.append(new_c)

    result = list(set(res))
    if not len(result) == len(restrictions):
        raise ValueError(
            "An error occured when parsing restrictions. If you mix lambdas and string-based restrictions, please define the lambda first."
        )

    return result


def compile_restrictions(
    restrictions: list, tune_params: dict, monolithic=False, format=None
) -> list[tuple[Union[str, FunctionType], list[str], Union[str, None]]]:
    """Parses restrictions from a list of strings into a list of strings or Functions and parameters used and source, or a single Function if monolithic is true."""
    restrictions = convert_constraint_lambdas(restrictions)

    # filter the restrictions to get only the strings
    restrictions_str, restrictions_ignore = [], []
    for r in restrictions:
        (restrictions_str if isinstance(r, str) else restrictions_ignore).append(r)
    if len(restrictions_str) == 0:
        return restrictions_ignore

    # parse the strings
    parsed_restrictions = parse_restrictions(restrictions_str, tune_params, monolithic=monolithic, format=format)

    # compile the parsed restrictions into a function
    compiled_restrictions: list[tuple] = list()
    for restriction, params_used in parsed_restrictions:
        if isinstance(restriction, str):
            # if it's a string, parse it to a function
            code_object = compile(restriction, "<string>", "exec")
            func = FunctionType(code_object.co_consts[0], globals())
            compiled_restrictions.append((func, params_used, restriction))
        elif isinstance(restriction, Constraint):
            # otherwise it already is a Constraint, pass it directly
            compiled_restrictions.append((restriction, params_used, None))
        else:
            raise ValueError(f"Restriction {restriction} is neither a string or Constraint {type(restriction)}")

    # return the restrictions and used parameters
    if len(restrictions_ignore) == 0:
        return compiled_restrictions

    # use the required parameters or add an empty tuple for unknown parameters of ignored restrictions
    noncompiled_restrictions = []
    for r in restrictions_ignore:
        if isinstance(r, tuple) and len(r) == 2 and isinstance(r[1], (list, tuple)):
            restriction, params_used = r
            noncompiled_restrictions.append((restriction, params_used, restriction))
        else:
            noncompiled_restrictions.append((r, [], r))
    return noncompiled_restrictions + compiled_restrictions


def check_matching_problem_size(cached_problem_size, problem_size):
    """Check the if requested problem size matches the problem size in the cache."""
    cached_problem_size_arr = np.array(cached_problem_size)
    problem_size_arr = np.array(problem_size)
    if cached_problem_size_arr.size != problem_size_arr.size or not (cached_problem_size_arr == problem_size_arr).all():
        raise ValueError(
            f"Cannot load cache which contains results for different problem_size, cache: {cached_problem_size}, requested: {problem_size}"
        )


def open_cachefile(cachefile, mode):
    """Open a cachefile for reading or writing (depending on mode)"""
    if cachefile[-3:] == ".gz":
        return gzip.open(cachefile, mode)
    return open(cachefile, mode)


def process_cache(cachefile, kernel_options, tuning_options, runner):
    """Cache file for storing tuned configurations.

    the cache file is stored using JSON and uses the following format:

    .. code-block:: python

        { device_name: "name of device"
          kernel_name: "name of kernel"
          problem_size: (int, int, int)
          tune_params_keys: list
          tune_params: dict
          objective: string
          cache: {
            "x1,x2,..xN": {"block_size_x": x1, ..., time=0.234342},
            "y1,y2,..yN": {"block_size_x": y1, ..., time=0.134233},
          }
        }


    The last two closing brackets are not required, and everything
    should work as expected if these are missing. This is to allow to continue
    from an earlier (abruptly ended) tuning session.

    """
    # caching only works correctly if tunable_parameters are stored in a dictionary
    if not isinstance(tuning_options.tune_params, dict):
        raise ValueError("Caching only works correctly when tunable parameters are stored in a dictionary")

    device_name = runner.get_device_info().name

    # if file does not exist, create new cache
    if not os.path.isfile(cachefile):
        if tuning_options.simulation_mode:
            raise ValueError(f"Simulation mode requires an existing cachefile: file {cachefile} does not exist")

        c = dict()
        c["device_name"] = device_name
        c["kernel_name"] = kernel_options.kernel_name
        c["problem_size"] = kernel_options.problem_size if not callable(kernel_options.problem_size) else "callable"
        c["tune_params_keys"] = list(tuning_options.tune_params.keys())
        c["tune_params"] = tuning_options.tune_params
        c["objective"] = tuning_options.objective
        c["cache"] = {}

        contents = json.dumps(c, cls=NpEncoder, indent="")[:-3]  # except the last "}\n}"

        # write the header to the cachefile
        with open_cachefile(cachefile, "wt") as f:
            f.write(contents)

        return {}

    # if file exists
    else:
        cached_data = read_cache(cachefile, open_cache=not tuning_options.simulation_mode)

        # if in simulation mode, use the device name from the cache file as the runner device name
        if runner.simulation_mode:
            device_name = cached_data["device_name"]

            # Is this always safe?
            runner.dev.name = device_name

        # check if it is safe to continue tuning from this cache
        if cached_data["device_name"] != device_name:
            raise ValueError(
                f"Cannot load cache which contains results for different device (cache: {cached_data['device_name']}, actual: {device_name})"
            )
        if cached_data["kernel_name"] != kernel_options.kernel_name:
            raise ValueError(
                f"Cannot load cache which contains results for different kernel (cache: {cached_data['kernel_name']}, actual: {kernel_options.kernel_name})"
            )
        if "problem_size" in cached_data and not callable(kernel_options.problem_size):
            check_matching_problem_size(cached_data["problem_size"], kernel_options.problem_size)
        if cached_data["tune_params_keys"] != list(tuning_options.tune_params.keys()):
            if all(key in tuning_options.tune_params for key in cached_data["tune_params_keys"]):
                raise ValueError(
                    f"All tunable parameters are present, but the order is wrong. \
                    This is not possible because the order must be preserved to lookup the correct configuration in the cache. \
                    Cache has order: {cached_data['tune_params_keys']}, tuning_options has: {list(tuning_options.tune_params.keys())}"
                )
            raise ValueError(
                f"Cannot load cache which contains results obtained with different tunable parameters. \
                Cache at '{cachefile}' has: {cached_data['tune_params_keys']}, tuning_options has: {list(tuning_options.tune_params.keys())}"
            )

        return cached_data["cache"]


def correct_open_cache(cachefile, open_cache=True):
    """If cache file was not properly closed, pretend it was properly closed."""
    with open_cachefile(cachefile, "rt") as f:
        filestr = f.read().strip()

    # if file was not properly closed, pretend it was properly closed
    if len(filestr) > 0 and filestr[-3:] not in ["}\n}", "}}}"]:
        # remove the trailing comma if any, and append closing brackets
        if filestr[-1] == ",":
            filestr = filestr[:-1]
        if len(filestr) > 0:
            filestr = filestr + "}\n}"
    else:
        if open_cache:
            # if it was properly closed, open it for appending new entries
            with open_cachefile(cachefile, "wt") as f:
                f.write(filestr[:-3] + ",")

    return filestr


def read_cache(cachefile, open_cache=True):
    """Read the cachefile into a dictionary, if open_cache=True prepare the cachefile for appending."""
    filestr = correct_open_cache(cachefile, open_cache)

    error_configs = {
        "ErrorConfig": ErrorConfig(),
        "InvalidConfig": InvalidConfig(),
        "CompilationFailedConfig": CompilationFailedConfig(),
        "RuntimeFailedConfig": RuntimeFailedConfig(),
    }

    # replace strings with ErrorConfig instances
    cache_data = json.loads(filestr)
    for element in cache_data["cache"].values():
        error = None
        for k, v in element.items():
            if isinstance(v, str) and v in error_configs:
                # This makes sure the old cache file format can still be used.
                error = error_configs[v]
        if error is not None:
            element["__error__"] = error

    return cache_data


def close_cache(cachefile):
    if not os.path.isfile(cachefile):
        raise ValueError("close_cache expects cache file to exist")

    with open_cachefile(cachefile, "rt") as fh:
        contents = fh.read()

    # close to file to make sure it can be read by JSON parsers
    if contents[-1] == ",":
        with open_cachefile(cachefile, "wt") as fh:
            fh.write(contents[:-1] + "}\n}")


def store_cache(key, params, cachefile, cache):
    """Stores a new entry (key, params) to the cachefile."""
    # logging.debug('store_cache called, cache=%s, cachefile=%s' % (tuning_options.cache, tuning_options.cachefile))
    if isinstance(cache, dict):
        if key not in cache:
            cache[key] = params

            # Convert ErrorConfig objects to string, wanted to do this inside the JSONconverter but couldn't get it to work
            output_params = params.copy()
            for k, v in output_params.items():
                if isinstance(v, ErrorConfig):
                    output_params[k] = str(v)

            if cachefile:
                with open_cachefile(cachefile, "at") as f:
                    f.write("\n" + json.dumps({key: output_params}, cls=NpEncoder)[1:-1] + ",")


def dump_cache(obj: str, tuning_options):
    """Dumps a string in the cache, this omits the several checks of store_cache() to speed up the process - with great power comes great responsibility!"""
    if isinstance(tuning_options.cache, dict) and tuning_options.cachefile:
        with open(tuning_options.cachefile, "at") as cachefile:
            cachefile.write(obj)


def possible_julia_vector_to_list(obj):
    """Convert a Julia vector to a Python list if needed."""
    if "VectorValue" in str(type(obj)):
        l = list(obj)
        l = [possible_julia_vector_to_list(e) for e in l]
        return l
    return obj


def is_julia_array(obj):
    """Check if an object is a Julia array."""
    return any([name in str(type(obj)) for name in ["ArrayValue", "VectorValue", "MatrixValue"]])


def julia_list_of_pairs_to_dict(params):
    if isinstance(params, dict) or "DictValue" in str(type(params)):
        raise ValueError(
            f"params {params} should not be a Julia dict, because it does not preserve order. Use a list of pairs instead."
        )
    params = [tuple([k, possible_julia_vector_to_list(tp)]) for k, tp in params]
    params = dict(params)
    return params


def infer_restrictions_from_cache(cache: dict):
    param_names = cache["tune_params_keys"]
    valid_param_config_set = set(
        tuple(result[param_name] for param_name in param_names)
        for result in cache["cache"].values()
        if "__error__" not in result
    )

    def restrictions_func(*param_values) -> bool:
        nonlocal valid_param_config_set
        return param_values in valid_param_config_set

    return FunctionConstraint(restrictions_func)


def infer_args_from_cache(cache: dict) -> dict:
    prob_size = cache["problem_size"]
    if isinstance(prob_size, str):
        raise ValueError(
            "Inferring kernel arguments from cache file that used callable for problem size is not possible"
        )
    elif isinstance(prob_size, int):
        prob_size = (prob_size,)

    inferred_args = dict(
        kernel_name=cache["kernel_name"],
        kernel_source="",
        problem_size=tuple(prob_size),
        arguments=[],
        tune_params=cache["tune_params"],
    )

    return inferred_args
