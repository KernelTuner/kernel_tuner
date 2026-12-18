# ruff: noqa
from __future__ import print_function

import json
import os
import pickle
import warnings
import datetime

import numpy as np
import pytest

import kernel_tuner.backends.nvcuda as nvcuda
import kernel_tuner.backends.opencl as opencl
import kernel_tuner.backends.pycuda as pycuda
import kernel_tuner.core as core
from kernel_tuner.interface import Options
from kernel_tuner.util import *

from .context import skip_if_no_cuda, skip_if_no_opencl, skip_if_no_pycuda

block_size_names = ["block_size_x", "block_size_y", "block_size_z"]


def test_get_grid_dimensions1():
    problem_size = (1024, 1024, 1)
    params = {"block_x": 41, "block_y": 37}

    grid_div = (["block_x"], ["block_y"], None)

    grid = get_grid_dimensions(problem_size, params, grid_div, block_size_names)

    assert len(grid) == 3
    assert isinstance(grid[0], int)
    assert isinstance(grid[1], int)

    assert grid[0] == 25
    assert grid[1] == 28
    assert grid[2] == 1

    grid = get_grid_dimensions(problem_size, params, (grid_div[0], None, None), block_size_names)

    assert grid[0] == 25
    assert grid[1] == 1024
    assert grid[2] == 1

    grid = get_grid_dimensions(problem_size, params, (None, grid_div[1], None), block_size_names)

    assert grid[0] == 1024
    assert grid[1] == 28
    assert grid[2] == 1

    grid = get_grid_dimensions(
        problem_size, params, (None, lambda p: p["block_x"], lambda p: p["block_y"] * p["block_x"]), block_size_names
    )

    assert grid[0] == 1024
    assert grid[1] == 25
    assert grid[2] == 1

    grid = get_grid_dimensions(problem_size, params, ("41", 37, None), block_size_names)

    assert grid[0] == 25
    assert grid[1] == 28
    assert grid[2] == 1

    grid = get_grid_dimensions(problem_size, params, (None, [2, "block_y"], None), block_size_names)

    assert grid[0] == 1024
    assert grid[1] == 14
    assert grid[2] == 1


def test_get_ndrange():
    """The ndrange is the number of work items the problem needs, in as many workgroups as the grid."""
    params = {"block_size_x": 256, "block_size_y": 4, "wpt": 4}
    names = ["block_size_x", "block_size_y", "block_size_z"]
    # default grid divisors (the block sizes): the problem size
    assert get_ndrange((1000, 30, 1), (None, None, None), params, names) == (1000, 30, 1)
    # each work item handles `wpt` elements along x
    assert get_ndrange((1000, 30, 1), (["block_size_x", "wpt"], None, None), params, names) == (250, 30, 1)
    # without a grid divisor, also if the block size is not a tunable parameter: the problem size
    assert get_ndrange((3, 1, 1), (None, None, None), {}, names) == (3, 1, 1)
    # a grid divisor of 1: the problem size is the number of workgroups, all their work items are needed
    assert get_ndrange((3, 1, 1), ([], None, None), params, names) == (768, 1, 1)
    # always the same number of workgroups as the grid
    for size in range(1, 1100, 7):
        for grid_div in ((None, None, None), (["block_size_x", "wpt"], None, None), ("block_size_x*3", None, None)):
            ndrange = get_ndrange((size, 1, 1), grid_div, params, names)
            grid = get_grid_dimensions((size, 1, 1), params, grid_div, names)
            assert -(-ndrange[0] // params["block_size_x"]) == grid[0]


def test_get_grid_dimensions2():
    problem_size = (1024, 1024, 1)
    params = {"block_x": 41, "block_y": 37}

    grid_div_x = ["block_x*8"]
    grid_div_y = ["(block_y+2)/8"]

    grid = get_grid_dimensions(problem_size, params, (grid_div_x, grid_div_y, None), block_size_names)

    assert grid[0] == 4
    assert grid[1] == 256


def test_get_grid_dimensions3():
    problem_size = (1024, 1024, 1)
    params = {"block_x": 41, "block_y": 37}

    grid_div_x = ["block_x", "block_y"]
    grid_div_y = ["(block_y+2)/8"]

    def assert_grid_dimensions(problem_size):
        grid = get_grid_dimensions(problem_size, params, (grid_div_x, grid_div_y, None), block_size_names)
        assert grid[0] == 1
        assert grid[1] == 256
        assert grid[2] == 1

    assert_grid_dimensions(problem_size)

    problem_size = (np.int32(1024), np.int64(1024), 1)
    assert_grid_dimensions(problem_size)


def test_get_problem_size1():
    problem_size = ("num_blocks_x", "num_blocks_y*3")
    params = {"num_blocks_x": 71, "num_blocks_y": 57}

    answer = get_problem_size(problem_size, params)
    assert answer[0] == 71
    assert answer[1] == 171
    assert answer[2] == 1


def test_get_problem_size2():
    problem_size = "num_blocks_x"
    params = {"num_blocks_x": 71}

    answer = get_problem_size(problem_size, params)
    assert answer[0] == 71
    assert answer[1] == 1
    assert answer[2] == 1


def test_get_problem_size3():
    with pytest.raises(TypeError):
        problem_size = (3.8, "num_blocks_y*3")
        params = {"num_blocks_y": 57}
        get_problem_size(problem_size, params)


def test_get_problem_size4():
    params = {"num_blocks_x": 71}

    answer = get_problem_size(lambda p: (p["num_blocks_x"], 1, 13), params)
    assert answer[0] == 71
    assert answer[1] == 1
    assert answer[2] == 13


def test_get_thread_block_dimensions():
    params = {"block_size_x": 123, "block_size_y": 257}

    threads = get_thread_block_dimensions(params)
    assert len(threads) == 3
    assert isinstance(threads[0], int)
    assert isinstance(threads[1], int)
    assert isinstance(threads[2], int)

    assert threads[0] == 123
    assert threads[1] == 257
    assert threads[2] == 1


def test_prepare_kernel_string():
    kernel = "this is a weird kernel"
    grid = (3, 7)
    threads = (1, 2, 3)
    params = dict()
    params["is"] = 8

    _, output = prepare_kernel_string("this", kernel, params, grid, threads, block_size_names, "", None)
    expected = (
        "#define grid_size_x 3\n"
        "#define grid_size_y 7\n"
        "#define block_size_x 1\n"
        "#define block_size_y 2\n"
        "#define block_size_z 3\n"
        "#define is 8\n"
        "#define kernel_tuner 1\n"
        "#line 1\n"
        "this is a weird kernel"
    )
    assert output == expected

    # Check custom defines
    defines = dict(foo=1, bar="custom", baz=lambda config: config["is"] * 5)

    _, output = prepare_kernel_string("this", kernel, params, grid, threads, block_size_names, "", defines)
    expected = "#define foo 1\n#define bar custom\n#define baz 40\n#line 1\nthis is a weird kernel"
    assert output == expected

    # Throw exception on invalid name (for instance, a space in the name)
    invalid_defines = {"invalid name": "1"}
    with pytest.raises(ValueError):
        prepare_kernel_string("this", kernel, params, grid, threads, block_size_names, "", invalid_defines)


def test_prepare_kernel_string_partial_loop_unrolling():
    kernel = """this is a weird kernel(what * language, is this, anyway* C) {
        #pragma unroll loop_unroll_factor_monkey
        for monkey in the forest {
            eat(banana);
        }
    }"""
    threads = (1, 2, 3)
    grid = (4, 5, 6)
    params = dict()
    params["loop_unroll_factor_monkey"] = 8

    _, output = prepare_kernel_string("this", kernel, params, grid, threads, block_size_names, "CUDA", None)
    assert "constexpr int loop_unroll_factor_monkey = 8;" in output

    params["loop_unroll_factor_monkey"] = 0
    _, output = prepare_kernel_string("this", kernel, params, grid, threads, block_size_names, "CUDA", None)
    assert "constexpr int loop_unroll_factor_monkey" not in output
    assert "#pragma unroll loop_unroll_factor_monkey" not in output


def test_replace_param_occurrences():
    kernel = "this is a weird kernel"
    params = dict()
    params["is"] = 8
    params["weird"] = 14

    new_kernel = replace_param_occurrences(kernel, params)
    assert new_kernel == "this 8 a 14 kernel"  # Note: The "is" in "this" should not be replaced

    new_kernel = replace_param_occurrences(kernel, dict())
    assert kernel == new_kernel

    params = dict()
    params["blablabla"] = 8
    new_kernel = replace_param_occurrences(kernel, params)
    assert kernel == new_kernel


def test_check_restrictions():
    params = {"a": 7, "b": 4, "c": 3}
    restrictions = [
        ["a==b+c"],
        ["a==b+c", "b==b", "a-b==c"],
        ["a==b+c", "b!=b", "a-b==c"],
        lambda p: p["a"] == p["b"] + p["c"],
    ]
    expected = [True, True, False, True]
    # test the call returns expected
    for r, e in zip(restrictions, expected):
        answer = check_restrictions(r, dict(zip(params.keys(), params.values())), False)
        assert answer == e


@skip_if_no_pycuda
def test_get_device_interface1():
    lang = "PYCUDA"
    dev = core.DeviceInterface(core.KernelSource("", "", lang=lang))
    assert isinstance(dev, core.DeviceInterface)
    assert isinstance(dev.dev, pycuda.PyCudaFunctions)


@skip_if_no_cuda
def test_get_device_interface2():
    lang = "NVCUDA"
    dev = core.DeviceInterface(core.KernelSource("", "", lang=lang))
    assert isinstance(dev, core.DeviceInterface)
    assert isinstance(dev.dev, nvcuda.CudaFunctions)


@skip_if_no_opencl
def test_get_device_interface3():
    lang = "OpenCL"
    dev = core.DeviceInterface(core.KernelSource("", "", lang=lang))
    assert isinstance(dev, core.DeviceInterface)
    assert isinstance(dev.dev, opencl.OpenCLFunctions)


def test_get_device_interface4():
    with pytest.raises(Exception):
        lang = "blabla"
        core.DeviceInterface(lang)


def assert_user_warning(f, args, substring=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f(*args)
        assert len(w) == 1
        assert issubclass(w[-1].category, UserWarning)
        if substring:
            assert substring in str(w[-1].message)


def assert_no_user_warning(f, args):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f(*args)
        assert len(w) == 0


def test_check_argument_list1():
    kernel_name = "test_kernel"
    kernel_string = """__kernel void test_kernel(int number, char * message, int * numbers) {
    numbers[get_global_id(0)] = numbers[get_global_id(0)] * number;
    }
    """
    args = [np.int32(5), "blah", np.array([1, 2, 3])]
    try:
        check_argument_list(kernel_name, kernel_string, args)
        print("Expected a TypeError to be raised")
        assert False
    except TypeError as e:
        print(str(e))
        assert "at position 1" in str(e)
    except Exception:
        print("Expected a TypeError to be raised")
        assert False


def test_check_argument_list2():
    kernel_name = "test_kernel"
    kernel_string = """__kernel void test_kernel
        (char number, double factors, int * numbers, const unsigned long * moreNumbers) {
        numbers[get_global_id(0)] = numbers[get_global_id(0)] * factors[get_global_id(0)] + number;
        }
        """
    args = [np.byte(5), np.float64(4.6), np.int32([1, 2, 3]), np.uint64([3, 2, 111])]
    assert_no_user_warning(check_argument_list, [kernel_name, kernel_string, args])


def test_check_argument_list3():
    kernel_name = "test_kernel"
    kernel_string = """__kernel void test_kernel (__global const ushort number, __global half * factors, __global long * numbers) {
        numbers[get_global_id(0)] = numbers[get_global_id(0)] * factors[get_global_id(0)] + number;
        }
        """
    args = [np.uint16(42), np.float16([3, 4, 6]), np.int32([300])]
    assert_user_warning(check_argument_list, [kernel_name, kernel_string, args], "at position 2")


def test_check_argument_list4():
    kernel_name = "test_kernel"
    kernel_string = """__kernel void test_kernel(__global const ushort number, __global half * factors, __global long * numbers) {
        numbers[get_global_id(0)] = numbers[get_global_id(0)] * factors[get_global_id(0)] + number;
        }
        """
    args = [np.uint16(42), np.float16([3, 4, 6]), np.int64([300]), np.ubyte(32)]
    assert_user_warning(check_argument_list, [kernel_name, kernel_string, args], "do not match in size")


def test_check_argument_list5():
    kernel_name = "my_test_kernel"
    kernel_string = """ //more complicated test function(because I can)

        __device__ float some_lame_device_function(float *a) {
            return a[0];
        }

        __global__ void my_test_kernel(double *a,
                                       float *b, int c,
                                       int d) {

            a[threadIdx.x] = b[blockIdx.x]*c*d;
        }
        """
    args = [
        np.array([1, 2, 3]).astype(np.float64),
        np.array([1, 2, 3]).astype(np.float32),
        np.int32(6),
        np.int32(7),
    ]
    assert_no_user_warning(check_argument_list, [kernel_name, kernel_string, args])


def test_check_argument_list6():
    kernel_name = "test_kernel"
    kernel_string = """// This is where we define test_kernel
        #define SUM(A, B) (A + B)
        __kernel void test_kernel
        (char number, double factors, int * numbers, const unsigned long * moreNumbers) {
        numbers[get_global_id(0)] = SUM(numbers[get_global_id(0)] * factors[get_global_id(0)], number);
        }
        // /test_kernel
        """
    args = [np.byte(5), np.float64(4.6), np.int32([1, 2, 3]), np.uint64([3, 2, 111])]
    check_argument_list(kernel_name, kernel_string, args)
    # test that no exception is raised
    assert True


def test_check_argument_list7():
    kernel_name = "test_kernel"
    kernel_string = """#define SUM(A, B) (A + B)
        // In this file we define test_kernel
        __kernel void another_kernel (char number, double factors, int * numbers, const unsigned long * moreNumbers)
        __kernel void test_kernel
        (double number, double factors, int * numbers, const unsigned long * moreNumbers) {
        numbers[get_global_id(0)] = SUM(numbers[get_global_id(0)] * factors[get_global_id(0)], number);
        }
        // /test_kernel
        """
    args = [np.byte(5), np.float64(4.6), np.int32([1, 2, 3]), np.uint64([3, 2, 111])]
    assert_user_warning(check_argument_list, [kernel_name, kernel_string, args])


def test_tuning_budget1():
    budget = TuningBudget()
    assert budget.get_evaluations_spent() == 0
    assert budget.get_evaluations_remaining() == float("inf")
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == 0.0

    budget.add_evaluations(9000)
    assert budget.get_evaluations_spent() == 9000
    assert budget.get_evaluations_remaining() == float("inf")
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == 0.0

    budget.add_time(seconds=9000)
    assert budget.get_evaluations_spent() == 9000
    assert budget.get_evaluations_remaining() == float("inf")
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == 0.0

def test_tuning_budget2():
    budget = TuningBudget(max_fevals=5)
    assert budget.get_evaluations_spent() == 0
    assert budget.get_evaluations_remaining() == 5
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == 0.0

    budget.add_evaluations(4)
    assert budget.get_evaluations_spent() == 4
    assert budget.get_evaluations_remaining() == 1
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == 4/5

    budget.add_evaluations(1)
    assert budget.get_evaluations_spent() == 5
    assert budget.get_evaluations_remaining() == 0
    assert budget.is_done()
    assert pytest.raises(StopCriterionReached, budget.raise_exception_if_done)
    assert budget.get_fraction_consumed() == 1.0


def test_tuning_budget3():
    # Two values are similar if they are within 0.01
    approx = lambda x: pytest.approx(x, abs=0.01)

    budget = TuningBudget(time_limit=5)
    assert budget.get_time_spent().total_seconds() == approx(0)
    assert budget.get_time_remaining().total_seconds() == approx(5)
    assert budget.get_evaluations_spent() == 0
    assert budget.get_evaluations_remaining() == float("inf")
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == approx(0.0)

    budget.add_evaluations(1)
    assert budget.get_time_spent().total_seconds() == approx(0)
    assert budget.get_time_remaining().total_seconds() == approx(5)
    assert budget.get_evaluations_spent() == 1
    assert budget.get_evaluations_remaining() == float("inf")
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == approx(0.0)

    budget.add_time(seconds=2)
    assert budget.get_time_spent().total_seconds() == approx(2)
    assert budget.get_time_remaining().total_seconds() == approx(3)
    assert budget.get_evaluations_spent() == 1
    assert budget.get_evaluations_remaining() == float("inf")
    assert not budget.is_done()
    budget.raise_exception_if_done() # Should not raise
    assert budget.get_fraction_consumed() == approx(2/5)

    budget.add_time(seconds=4)
    assert budget.get_time_spent().total_seconds() == approx(6)
    assert budget.get_time_remaining().total_seconds() == approx(0)
    assert budget.get_evaluations_spent() == 1
    assert budget.get_evaluations_remaining() == float("inf")
    assert budget.is_done()
    assert pytest.raises(StopCriterionReached, budget.raise_exception_if_done)
    assert budget.get_fraction_consumed() == 1.0


def test_check_tune_params_list():
    tune_params = dict(
        zip(
            ["one_thing", "led_to_another", "and_before_you_know_it", "grid_size_y"],
            [1, 2, 3, 4],
        )
    )
    try:
        check_tune_params_list(tune_params, None)
        print("Expected a ValueError to be raised")
        assert False
    except ValueError as e:
        print(str(e))
        assert "Tune parameter grid_size_y with value 4 has a forbidden name!" == str(e)
    except Exception:
        print("Expected a ValueError to be raised")
        assert False


def test_check_tune_params_list2():
    tune_params = dict(zip(["rock", "paper", "scissors"], [1, 2, 3]))
    check_tune_params_list(tune_params, None)
    # test that no exception is raised
    assert True


def test_check_tune_params_list3():
    # test that exception is raised when tunable parameter is passed that needs an NVMLObserver
    for param in ["nvml_pwr_limit", "nvml_gr_clock", "nvml_mem_clock"]:
        tune_params = {param: []}
        with pytest.raises(ValueError, match=r".*NVMLObserver.*"):
            check_tune_params_list(tune_params, None)
        with pytest.raises(ValueError, match=r".*NVMLObserver.*"):
            check_tune_params_list(tune_params, [])


def test_append_default_block_size_names():
    assert append_default_block_size_names(None) is None
    assert append_default_block_size_names([]) == ["block_size_x", "block_size_y", "block_size_z"]
    # a tuple is accepted as well, and the names passed in are not modified
    names = ("bx",)
    assert append_default_block_size_names(names) == ["bx", "block_size_y", "block_size_z"]
    names = ["bx", "by"]
    assert append_default_block_size_names(names) == ["bx", "by", "block_size_z"]
    assert names == ["bx", "by"]
    assert append_default_block_size_names(["bx", "by", "bz", "bw"]) == ["bx", "by", "bz", "bw"]


def test_check_block_size_params_names_list():
    def test_warnings(function, args, number, warning_type):
        with warnings.catch_warnings(record=True) as w:
            # Cause all warnings to always be triggered.
            warnings.simplefilter("always")
            # Trigger a warning.
            function(*args)
            # Verify some things
            assert len(w) == number
            for warn in w:
                assert issubclass(warn.category, warning_type)

    # check warning triggers for both unused blocksize names
    block_size_names = ["block_size_a", "block_size_b"]
    tune_params = dict(zip(["hyper", "ultra", "mega", "turbo"], [1, 2, 3, 4]))
    test_warnings(
        check_block_size_params_names_list,
        [block_size_names, tune_params],
        2,
        UserWarning,
    )

    # check warning does not triger when nondefault block size names are used correctly
    block_size_names = ["block_size_a", "block_size_b"]
    tune_params = dict(zip(["block_size_a", "block_size_b", "many_other_things"], [1, 2, 3]))
    test_warnings(check_block_size_params_names_list, [block_size_names, tune_params], 0, None)

    # check that a warning is issued when none of the default names are used and no alternative names are specified
    block_size_names = None
    tune_params = dict(zip(["block_size_a", "block_size_b", "many_other_things"], [1, 2, 3]))
    test_warnings(
        check_block_size_params_names_list,
        [block_size_names, tune_params],
        1,
        UserWarning,
    )

    # no warning when the kernel does not need tunable parameters that set the thread block dimensions
    tune_params = dict(zip(["block_size_a", "block_size_b", "many_other_things"], [1, 2, 3]))
    test_warnings(check_block_size_params_names_list, [None, tune_params, False], 0, None)

    # check that no error is raised when any of the default block size names is being used
    block_size_names = None
    tune_params = dict(zip(["block_size_x", "several_other_things"], [[1, 2, 3, 4], [2, 4]]))
    test_warnings(check_block_size_params_names_list, [block_size_names, tune_params], 0, None)


def test_get_kernel_string_func():
    # test whether passing a function instead of string works
    def gen_kernel(params):
        return "__global__ void kernel_name() { %s }" % params["block_size_x"]

    params = {"block_size_x": "//do that kernel thing!"}
    expected = "__global__ void kernel_name() { //do that kernel thing! }"
    answer = get_kernel_string(gen_kernel, params)
    assert answer == expected


def test_get_kernel_string_filename_not_found():
    # when the string looks like a filename, but the file does not exist
    # check if throws an exception
    bogus_filename = "filename_3456789.cu"
    with pytest.raises(FileNotFoundError):
        get_kernel_string(bogus_filename)


def test_looks_like_a_filename1():
    string = "filename.c"
    assert looks_like_a_filename(string)


def test_looks_like_a_filename2():
    string = "__global__ void kernel_name() { //do that kernel thing! }"
    assert not looks_like_a_filename(string)


def test_read_write_file():
    filename = get_temp_filename()

    my_string = "this is the test string"
    try:
        write_file(filename, my_string)
        with open(filename, "r") as f:
            answer = f.read()
        assert my_string == answer
        answer2 = read_file(filename)
        assert my_string == answer2

    finally:
        delete_temp_file(filename)


def test_normalize_verify_function():
    assert normalize_verify_function(None) is None

    def verify1(answer, result_host):
        return True

    v = normalize_verify_function(verify1)
    assert v(1, 2, atol=3)

    def verify2(answer, result_host, atol):
        return True

    v = normalize_verify_function(verify2)
    assert v(1, 2, atol=3)

    v = normalize_verify_function(lambda a, b: True)
    assert v(1, 2, atol=3)

    v = normalize_verify_function(lambda a, b, atol: True)
    assert v(1, 2, atol=3)



def test_normalize_call_function_none():
    assert normalize_call_function(None) is None

@pytest.mark.parametrize(
    "func",
    [
        lambda f, a, k: f(*a, **k),
        lambda f, a, k, grid: f(*a, **k),
        lambda f, a, k, grid, threads: f(*a, **k),
        lambda f, a, k, grid, threads, params: f(*a, **k),
    ],
)
def test_normalize_call_function(func):
    v = normalize_call_function(func)

    def kernel(x):
        return x + 1

    assert v(kernel, (1,), {}, grid=1, threads=2, params=3) == 2


def test_normalize_call_function_launch():
    """The launch options are only passed to call functions that take them."""

    def call_with_launch(kernel_function, args, kwargs, grid, launch=None):
        return grid, launch

    def call_with_all(kernel_function, args, kwargs, grid, threads, params, launch=None):
        return launch

    def call_without_launch(kernel_function, args, kwargs, grid, threads, params):
        return params

    assert normalize_call_function(call_with_launch)(None, (), {}, 1, 2, 3, launch={"stream": 0}) == (1, {"stream": 0})
    assert normalize_call_function(call_with_launch)(None, (), {}, 1, 2, 3) == (1, None)
    assert normalize_call_function(call_with_all) is call_with_all
    assert normalize_call_function(call_without_launch)(None, (), {}, 1, 2, 3, launch={"stream": 0}) == 3


def call_with_grid(kernel_function, args, kwargs, grid):
    return kernel_function(*args, grid)


def test_normalize_call_function_picklable():
    """Normalized call functions can be pickled, to send them to worker processes that compile kernels."""
    v = pickle.loads(pickle.dumps(normalize_call_function(call_with_grid)))
    assert v(lambda x, grid: x + grid, (1,), {}, grid=2, threads=3, params=4) == 3
    assert normalize_call_function(v) is v

class MockRunner:
    simulation_mode = False

    def __init__(self, dev):
        self.dev = dev

    def get_device_info(self):
        return self.dev

def test_process_cache():
    def assert_open_cachefile_is_correctly_parsed(cache):
        with open(cache, "r") as cachefile:
            filestr = cachefile.read()
            if filestr[-1] == ",":
                filestr = filestr[:-1]
            file_contents = filestr + "}\n}"
        cache_object = json.loads(file_contents)
        assert cache_object["device_name"] == "test_device"
        assert cache_object["kernel_name"] == "test_kernel"

    # get temp filename, but remove the file
    cache = get_temp_filename(suffix=".json")
    delete_temp_file(cache)

    kernel_options = Options(kernel_name="test_kernel", problem_size=(1, 2))
    tuning_options = Options(
        cache=cache,
        tune_params=Options(x=[1, 2, 3, 4]),
        simulation_mode=False,
        objective="time",
    )
    runner = MockRunner(Options(name="test_device"))

    try:
        # call process_cache without pre-existing cache
        tuning_options.cachefile = cache
        tuning_options.cache = process_cache(cache, kernel_options, tuning_options, runner)

        # check if file has been created
        assert os.path.isfile(cache)
        assert_open_cachefile_is_correctly_parsed(cache)
        assert isinstance(tuning_options.cache, dict)
        assert len(tuning_options.cache) == 0

        # store one entry in the cache
        params = {"x": 4, "time": np.float32(0.1234)}
        store_cache("4", params, cache, tuning_options.cache)
        assert len(tuning_options.cache) == 1

        # store another entry in the cache
        params2 = {"x": 6, "time": InvalidConfig()}
        store_cache("6", params2, cache, tuning_options.cache)
        assert len(tuning_options.cache) == 2

        # close the cache
        close_cache(cache)

        # now test process cache with a pre-existing cache file
        tuning_options.cache = process_cache(cache, kernel_options, tuning_options, runner)
        assert_open_cachefile_is_correctly_parsed(cache)

        assert tuning_options.cache["4"]["time"] == params["time"]

        # check if ErrorConfig stored in objective value is converted to __error__
        print(tuning_options.cache["6"])
        assert isinstance(tuning_options.cache["6"]["__error__"], ErrorConfig)

        # check that exceptions are raised when using a cache file for
        # a different kernel, device, or parameter set
        with pytest.raises(ValueError) as excep:
            kernel_options.kernel_name = "wrong_kernel"
            tuning_options.cache = process_cache(cache, kernel_options, tuning_options, runner)
        assert "kernel" in str(excep.value)

        # correct the kernel name from last test
        kernel_options.kernel_name = "test_kernel"

        with pytest.raises(ValueError) as excep:
            runner.dev.name = "wrong_device"
            tuning_options.cache = process_cache(cache, kernel_options, tuning_options, runner)
        assert "device" in str(excep.value)

        # correct the device from last test
        runner.dev.name = "test_device"

        with pytest.raises(ValueError) as excep:
            tuning_options.tune_params["y"] = ["a", "b"]
            tuning_options.cache = process_cache(cache, kernel_options, tuning_options, runner)
        assert "parameter" in str(excep.value)

    finally:
        delete_temp_file(cache)
        # pass


def test_process_metrics():
    params = {"x": 15, "b": 12}
    metrics = dict()
    metrics["y"] = lambda p: p["x"]

    # test if lambda function is correctly evaluated
    params = process_metrics(params, metrics)
    assert params["y"] == params["x"]

    # test if we can do the same with a string
    params = {"x": 15, "b": 12}
    metrics["y"] = "x"
    params = process_metrics(params, metrics)
    assert params["y"] == params["x"]

    # test if composability works correctly
    params = {"x": 15, "b": 12}
    metrics = dict()
    metrics["y"] = "x"
    metrics["z"] = "y"
    params = process_metrics(params, metrics)
    assert params["z"] == params["x"]

    # test ValueError is raised when metrics is not a dictionary
    with pytest.raises(ValueError):
        params = process_metrics(params, list())

    # # test ValueError is raised when b already exists in params
    # params = {"x": 15, "b": 12}
    # metrics = dict()
    # metrics["b"] = "x"
    # params = process_metrics(params, metrics)
    # assert params["b"] == 15

    # test if a metric overrides any existing metrics
    params = {"x": 15, "b": 12}
    metrics = dict()
    metrics["b"] = "x"
    params = process_metrics(params, metrics)
    assert params["b"] == 15


def test_parse_restrictions():
    tune_params = {"block_size_x": [50, 100], "use_padding": [0, 1]}
    restrict = ["block_size_x != 320"]
    restrictions = [
        "block_size_x != 320",
        "use_padding == 0 or block_size_x % 32 != 0",
        "50 <= block_size_x * use_padding < 100",
    ]

    # test the monolithic parsed function
    parsed = parse_restrictions(restrict, tune_params, monolithic=True)[0]
    expected = "params[params_index['block_size_x']] != 320"
    assert expected in parsed[0]

    # test the split parsed function
    parsed_multi = parse_restrictions(restrictions, tune_params)
    assert isinstance(parsed_multi, list) and isinstance(parsed_multi[0], tuple)
    assert len(parsed_multi) == 3
    parsed, params = parsed_multi[0]
    assert restrictions[0] in parsed
    assert params == ["block_size_x"]
    parsed, params = parsed_multi[1]
    assert restrictions[1] in parsed
    assert all(param in tune_params for param in params)
    parsed, params = parsed_multi[2]
    assert restrictions[2] in parsed
    assert all(param in tune_params for param in params)


def test_check_matching_problem_size():
    # these should error
    with pytest.raises(ValueError):
        check_matching_problem_size(42, 1000)
    with pytest.raises(ValueError):
        check_matching_problem_size([42, 1], 42)
    with pytest.raises(ValueError):
        check_matching_problem_size([42, 0], 42)
    with pytest.raises(ValueError):
        check_matching_problem_size(None, 42)
    # these should not error
    check_matching_problem_size(1000, (1000,))
    check_matching_problem_size([1000], 1000)
    check_matching_problem_size(1000, 1000)
    check_matching_problem_size(1000, [1000])
    check_matching_problem_size(
        [
            1000,
        ],
        1000,
    )


def test_convert_constraint_lambdas():

    restrictions = [
        lambda p: 32 <= p["block_size_x"] * p["block_size_y"] <= 1024,
        "32 <= block_size_x*block_size_y <= 512",
        lambda p: p["block_size_z"] < 8,
    ]

    result = convert_constraint_lambdas(restrictions)
    print(result)
    expected = [
        "32 <= block_size_x * block_size_y <= 1024",
        "block_size_z < 8",
        "32 <= block_size_x*block_size_y <= 512",
    ]

    assert sorted(result) == sorted(expected)

    restrictions2 = []
    restrictions2 += [lambda p: 32 <= p["block_size_x"] * p["block_size_y"] <= 1024]
    restrictions2 += [lambda p: p["block_size_z"] < 8]

    result2 = convert_constraint_lambdas(restrictions2)
    print(result2)
    expected2 = ["block_size_z < 8", "32 <= block_size_x * block_size_y <= 1024"]

    assert sorted(result2) == sorted(expected2)


def test_convert_constraint_lambdas_illformatted():
    """Test a number of different ways to define the restrictions.

    These are currently not supported but we would like to support them in the future.
    That is why this test expects an exception

    """
    restrictions = [
        "32 <= block_size_x*block_size_y <= 512",
        lambda p: 32 <= p["block_size_x"] * p["block_size_y"] <= 1024,
        lambda p: p["block_size_z"] < 8,
    ]

    expected = [
        "32 <= block_size_x * block_size_y <= 1024",
        "block_size_z < 8",
        "32 <= block_size_x*block_size_y <= 512",
    ]

    try:
        result = convert_constraint_lambdas(restrictions)
        print(result)
    except ValueError:
        pass


class JuliaError(Exception):
    """Stand-in for JuliaCall's JuliaError, which holds the Julia exception in `exception`."""

    def __init__(self, exception):
        super().__init__(exception)
        self.exception = exception


def test_is_interrupt():
    from kernel_tuner.util import is_interrupt, raise_if_interrupt

    assert is_interrupt(KeyboardInterrupt())
    assert is_interrupt(JuliaError("InterruptException()"))
    assert is_interrupt(JuliaError("Python: KeyboardInterrupt"))  # from Python code called from Julia
    assert not is_interrupt(JuliaError("BoundsError()"))
    assert not is_interrupt(RuntimeError("Kernel launch failed"))

    # an interrupt re-raised as another exception by a backend
    try:
        try:
            raise JuliaError("InterruptException()")
        except JuliaError as e:
            raise RuntimeError("Julia synchronize failed") from e
    except RuntimeError as e:
        assert is_interrupt(e)
        with pytest.raises(KeyboardInterrupt):
            raise_if_interrupt(e)

    raise_if_interrupt(RuntimeError("not an interrupt"))  # does nothing
