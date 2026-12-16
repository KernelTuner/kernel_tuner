"""A kernel without a DSL that Kernel Tuner supports: PyTorch operations, launched by a user-defined call function."""

from kernel_tuner import autotune

launches = []


def call_torch(kernel_function, args, kwargs, grid, threads, params, launch=None):
    """Record the launch dimensions and options, then call the kernel."""
    launches.append((grid, threads, launch))
    return kernel_function(*args, **kwargs)


# the best configuration has the highest score, which is the scale factor
AUTOTUNE = dict(
    tune_params={"factor": [1.0, 2.0, 3.0]},
    key=["n"],
    call_function=call_torch,
    metrics={"score": lambda p: p["factor"]},
    objective="score",
    objective_higher_is_better=True,
)


@autotune(**AUTOTUNE)
def scale(c, a, n):
    c.copy_(a * factor)  # noqa: F821, factor is a tunable parameter
