"""Tests for the transfer warm start (kernel_tuner.transfer)."""

import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

import kernel_tuner
from kernel_tuner.interface import strategy_map
from kernel_tuner.searchspace import Searchspace
from kernel_tuner.transfer import (
    TransferWarmStart,
    config_key,
    default_transfer_options,
    efficiencies,
    get_transfer_options,
    load_source,
)
from kernel_tuner.util import InvalidConfig

from .context import skip_if_no_pyatf

cache_filename = Path(__file__).parent / "strategies" / "test_cache_file.json"
simple_cache_filename = Path(__file__).parent / "test_cache_file.json"


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def no_references(monkeypatch):
    """Selection and re-weighting are tested without the random references that are evaluated by default."""
    import kernel_tuner.transfer as transfer_module

    description, _ = transfer_module.default_transfer_options["reference_interval"]
    monkeypatch.setitem(transfer_module.default_transfer_options, "reference_interval", (description, None))


def make_searchspace(num_x=6, num_y=3):
    tune_params = {"x": list(range(1, num_x + 1)), "y": list(range(1, num_y + 1))}
    return Searchspace(tune_params, [], 1024)


def make_source(searchspace, func):
    """A source as a dictionary from configuration key to objective value."""
    return {config_key(c): func(*c) for c in searchspace.list}


def run_phase(transfer, target, max_evaluations=100):
    """Run the portfolio phase against a target given as a dictionary from key to cost, returns the configurations."""
    evaluated = []
    while len(evaluated) < max_evaluations:
        param_config = transfer.next()
        if param_config is None:
            break
        transfer.update(param_config, target[config_key(param_config)])
        evaluated.append(param_config)
    return evaluated


def portfolio_value(transfer, portfolio):
    """The objective F of a portfolio for uniform weights: the mean over the sources of the best efficiency."""
    indices = [transfer.candidates.index(tuple(c)) for c in portfolio]
    return float(np.mean(np.max(transfer._efficiency[:, indices], axis=1)))


# --------------------------------------------------------------------------------------------------------------------
# options, efficiency, loading sources
# --------------------------------------------------------------------------------------------------------------------


def test_options_defaults_and_validation():
    options = get_transfer_options(None)
    assert set(options.keys()) == set(default_transfer_options.keys())
    assert options["adaptive"] is True
    assert get_transfer_options(dict(eta=3))["eta"] == 3
    with pytest.raises(ValueError):
        get_transfer_options(dict(unknown_option=1))
    for invalid in [dict(max_evaluations=0), dict(eta=-1), dict(theta=0), dict(pseudo_count=0), dict(tolerance=-0.1)]:
        with pytest.raises(ValueError):
            get_transfer_options(invalid)


def test_efficiencies():
    # minimization: best value divided by the value
    np.testing.assert_allclose(efficiencies([2.0, 4.0, 8.0]), [1.0, 0.5, 0.25])
    # maximization: value divided by the best value
    np.testing.assert_allclose(efficiencies([2.0, 4.0, 8.0], higher_is_better=True), [0.25, 0.5, 1.0])
    # failed (inf) and missing (nan) configurations have an efficiency of zero
    np.testing.assert_allclose(efficiencies([2.0, np.inf, np.nan, 4.0]), [1.0, 0.0, 0.0, 0.5])
    np.testing.assert_allclose(efficiencies([np.inf, np.nan]), [0.0, 0.0])
    # non-positive values fall back to min-max scaling
    np.testing.assert_allclose(efficiencies([-1.0, 0.0, 1.0]), [1.0, 0.5, 0.0])


def test_load_source_cache_file(tmp_path):
    param_names = ["block_size_x", "test_string", "test_single", "test_bool", "test_mixed"]
    values = load_source(cache_filename, param_names, "time")
    assert len(values) == 15
    assert "128,alg_2,15,True,2.45" in values
    assert all(isinstance(v, float) for v in values.values())

    # gzip-compressed cache files, given as string
    with open(cache_filename) as f:
        contents = f.read()
    compressed = tmp_path / "cache.json.gz"
    with gzip.open(compressed, "wt") as f:
        f.write(contents)
    assert load_source(str(compressed), param_names, "time") == values

    # the contents of a cache file as a dictionary
    assert load_source(json.loads(contents), param_names, "time") == values

    # a source for a different search space is refused
    with pytest.raises(ValueError):
        load_source(cache_filename, ["block_size_x"], "time")
    with pytest.raises(ValueError):
        load_source(tmp_path / "does_not_exist.json", param_names, "time")


def test_load_source_results_and_failures():
    param_names = ["x", "y"]
    results = [
        {"x": 1, "y": 1, "time": 2.0},
        {"x": 2, "y": 1, "time": "InvalidConfig"},  # old style failure
        {"x": 3, "y": 1, "time": 1.0, "__error__": InvalidConfig()},  # new style failure
        {"x": 4, "y": 1, "time": float("nan")},
        {"x": 1, "y": 1, "time": 3.0},  # duplicate, the first valid value is kept
    ]
    values = load_source(results, param_names, "time")
    assert values == {"1,1": 2.0, "2,1": None, "3,1": None, "4,1": None}

    # dictionary from key to value or to result, where the parameter order of the target is used for the key
    assert load_source({"1,1": 2.0, "2,1": None, "3,1": "error"}, param_names, "time") == {
        "1,1": 2.0,
        "2,1": None,
        "3,1": None,
    }
    assert load_source({"ignored": {"y": 5, "x": 7, "time": 1.5}}, param_names, "time") == {"7,5": 1.5}

    with pytest.raises(ValueError):
        load_source([{"x": 1, "time": 2.0}], param_names, "time")
    with pytest.raises(ValueError):
        load_source(42, param_names, "time")


# --------------------------------------------------------------------------------------------------------------------
# static portfolio
# --------------------------------------------------------------------------------------------------------------------


def test_static_portfolio_covers_every_source(no_references):
    searchspace = make_searchspace()
    # three sources with their optimum at different configurations
    sources = [
        make_source(searchspace, lambda x, y: 1 + abs(x - 1) + abs(y - 1)),
        make_source(searchspace, lambda x, y: 1 + abs(x - 6) + abs(y - 3)),
        make_source(searchspace, lambda x, y: 1 + abs(x - 3) + abs(y - 2)),
    ]
    transfer = TransferWarmStart(sources, searchspace, "time")
    portfolio = transfer.static_portfolio()

    # the first configuration is the one with the best mean efficiency over the sources
    mean_efficiency = transfer._efficiency.mean(axis=0)
    assert portfolio[0] == transfer.candidates[int(np.argmax(mean_efficiency))]

    # the portfolio is at most as long as the number of sources and then contains the optimum of every source
    assert len(portfolio) <= len(sources)
    assert portfolio_value(transfer, portfolio) == pytest.approx(1.0)
    assert len(set(portfolio)) == len(portfolio)

    # every prefix is the portfolio of that size
    for size in range(1, len(portfolio) + 1):
        assert transfer.static_portfolio(size) == portfolio[:size]


@pytest.mark.parametrize("seed", range(5))
def test_static_portfolio_approximation_guarantee(seed, no_references):
    rng = np.random.default_rng(seed)
    searchspace = make_searchspace(4, 3)
    sources = [make_source(searchspace, lambda x, y: float(rng.uniform(1, 10))) for _ in range(4)]
    transfer = TransferWarmStart(sources, searchspace, "time")
    for size in (1, 2, 3):
        greedy = portfolio_value(transfer, transfer.static_portfolio(size))
        optimal = max(portfolio_value(transfer, p) for p in itertools.combinations(transfer.candidates, size))
        assert greedy >= (1 - 1 / math.e) * optimal - 1e-12
        if size == 1:
            assert greedy == pytest.approx(optimal)


def test_static_portfolio_failed_and_missing_configurations(no_references):
    searchspace = make_searchspace()
    complete = make_source(searchspace, lambda x, y: x + y)
    partial = {"6,3": 1.0, "5,3": 2.0, "1,1": None, "100,100": 0.1}  # the last one is not in the search space
    transfer = TransferWarmStart([complete, partial], searchspace, "time")
    assert len(transfer.candidates) == searchspace.size
    portfolio = transfer.static_portfolio()
    assert set(portfolio) == {(1, 1), (6, 3)}

    # only configurations that occur in a source are candidates
    transfer = TransferWarmStart([partial], searchspace, "time")
    assert set(transfer.candidates) == {(1, 1), (5, 3), (6, 3)}
    assert transfer.static_portfolio() == [(6, 3)]


def test_higher_is_better(no_references):
    searchspace = make_searchspace()
    source = make_source(searchspace, lambda x, y: x * y)
    assert TransferWarmStart([source], searchspace, "GFLOP/s", higher_is_better=True).static_portfolio() == [(6, 3)]
    assert TransferWarmStart([source], searchspace, "time").static_portfolio() == [(1, 1)]


def test_no_candidates(no_references):
    searchspace = make_searchspace()
    transfer = TransferWarmStart([{"100,100": 1.0}], searchspace, "time")
    assert transfer.next() is None
    assert transfer.stop_reason == "no_candidates"
    with pytest.raises(ValueError):
        TransferWarmStart([], searchspace, "time")


# --------------------------------------------------------------------------------------------------------------------
# adaptive re-weighting
# --------------------------------------------------------------------------------------------------------------------


def test_initial_weights_are_normalized_priors(no_references):
    searchspace = make_searchspace()
    sources = [make_source(searchspace, lambda x, y: x + y)] * 3
    transfer = TransferWarmStart(sources, searchspace, "time")
    np.testing.assert_allclose(transfer.weights, [0.25] * 4)
    np.testing.assert_allclose(transfer.ranking_losses, [0.5] * 4)
    assert transfer.null_weight == pytest.approx(0.25)

    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(priors=[1, 2, 3], null_prior=2))
    np.testing.assert_allclose(transfer.weights, np.array([2, 1, 2, 3]) / 8)

    # the null source may not end the portfolio phase before anything has been evaluated
    with pytest.raises(ValueError):
        TransferWarmStart(sources, searchspace, "time", options=dict(null_prior=10))
    with pytest.raises(ValueError):
        TransferWarmStart(sources, searchspace, "time", options=dict(priors=[1, 2]))


def test_ranking_loss(no_references):
    searchspace = make_searchspace()
    same = make_source(searchspace, lambda x, y: x + 10 * y)
    opposite = make_source(searchspace, lambda x, y: 100 - x - 10 * y)
    constant = make_source(searchspace, lambda x, y: 1.0)
    partial = {"1,1": 1.0, "2,1": 2.0}
    pseudo_count = 2.0
    transfer = TransferWarmStart(
        [same, opposite, constant, partial], searchspace, "time", options=dict(pseudo_count=pseudo_count)
    )

    # a single evaluation gives no pairs, so nothing changes
    transfer.update((1, 1), 1.0)
    np.testing.assert_allclose(transfer.ranking_losses, [0.5] * 5)
    np.testing.assert_allclose(transfer.weights, [0.2] * 5)

    # three evaluations give three pairs; the target agrees with the first source
    transfer.update((2, 1), 2.0)
    transfer.update((3, 2), 5.0)
    expected = [
        0.5,  # null source
        (0.5 * pseudo_count + 0) / (pseudo_count + 3),  # all pairs concordant
        (0.5 * pseudo_count + 3) / (pseudo_count + 3),  # all pairs discordant
        (0.5 * pseudo_count + 1.5) / (pseudo_count + 3),  # all pairs tied in the source
        (0.5 * pseudo_count + 0) / (pseudo_count + 1),  # only one pair is in the source
    ]
    np.testing.assert_allclose(transfer.ranking_losses, expected)
    assert transfer.weights.sum() == pytest.approx(1.0)
    weights = transfer.source_weights
    assert weights["source_0"] > weights["source_3"] > transfer.null_weight > weights["source_1"]
    assert weights["source_2"] == pytest.approx(transfer.null_weight)

    # configurations that are not in any source are ignored
    before = transfer.weights.copy()
    transfer.update((100, 100), 1.0)
    np.testing.assert_allclose(transfer.weights, before)


def test_ranking_loss_ties_and_failures(no_references):
    searchspace = make_searchspace()
    source = {"1,1": 1.0, "2,1": 2.0, "3,1": None, "4,1": None}
    transfer = TransferWarmStart([source], searchspace, "time", options=dict(tolerance=0.05, pseudo_count=1.0))
    transfer.update((1, 1), 1.0)
    # within the tolerance on the target: tied, loss of 1/2
    transfer.update((2, 1), 1.04)
    assert transfer._loss_sum[0] == pytest.approx(0.5)
    assert transfer._num_pairs[0] == 1
    # failed on the target and in the source, the valid configurations are better in both: concordant
    transfer.update((3, 1), math.inf)
    assert transfer._loss_sum[0] == pytest.approx(0.5)
    assert transfer._num_pairs[0] == 3
    # both failed in both: tied with (3,1), concordant with the others
    transfer.update((4, 1), None)
    assert transfer._loss_sum[0] == pytest.approx(1.0)
    assert transfer._num_pairs[0] == 6


def test_static_equals_adaptive_without_temperature(no_references):
    searchspace = make_searchspace()
    rng = np.random.default_rng(1)
    sources = [make_source(searchspace, lambda x, y: float(rng.uniform(1, 10))) for _ in range(4)]
    target = make_source(searchspace, lambda x, y: float(rng.uniform(1, 10)))
    static = TransferWarmStart(sources, searchspace, "time").static_portfolio()
    for options in [dict(adaptive=False), dict(eta=0.0)]:
        transfer = TransferWarmStart(sources, searchspace, "time", options=options)
        assert run_phase(transfer, target) == static
        assert transfer.stop_reason == "no_gain"
        np.testing.assert_allclose(transfer.weights, [0.2] * 5)

    # also with adaptive weights, the first two configurations are those of the static portfolio
    transfer = TransferWarmStart(sources, searchspace, "time")
    assert run_phase(transfer, target, max_evaluations=2) == static[:2]


def test_adaptive_follows_related_source(no_references):
    searchspace = make_searchspace(8, 4)
    rng = np.random.default_rng(3)
    related = make_source(searchspace, lambda x, y: float(rng.uniform(1, 10)))
    unrelated = [make_source(searchspace, lambda x, y: float(rng.uniform(1, 10))) for _ in range(3)]
    target = related  # the target is identical to one of the sources
    transfer = TransferWarmStart(unrelated + [related], searchspace, "time", options=dict(restart=True))
    evaluated = run_phase(transfer, target, max_evaluations=12)
    weights = transfer.source_weights
    assert max(weights, key=weights.get) == "source_3"
    assert weights["source_3"] > 0.5
    # the optimum of the related source, and thereby of the target, is among the evaluated configurations
    optimum = min(target, key=target.get)
    assert optimum in [config_key(c) for c in evaluated]


def test_null_source_ends_portfolio_phase(no_references):
    searchspace = make_searchspace(8, 4)
    sources = [
        make_source(searchspace, lambda x, y: x + 10 * y),
        make_source(searchspace, lambda x, y: 2 * x + 10 * y + 1),
    ]
    # the target orders all configurations in the opposite way
    target = make_source(searchspace, lambda x, y: 100 - x - 10 * y)
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(restart=True))
    evaluated = run_phase(transfer, target, max_evaluations=20)
    assert transfer.stop_reason == "null_source"
    assert transfer.null_weight > 0.5
    assert 2 <= len(evaluated) < 20

    # without adaptive weights, the null source has no influence
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(restart=True, adaptive=False))
    assert len(run_phase(transfer, target, max_evaluations=20)) == 20


def test_restart(no_references):
    searchspace = make_searchspace()
    source = make_source(searchspace, lambda x, y: x + y)
    target = source
    transfer = TransferWarmStart([source], searchspace, "time")
    assert run_phase(transfer, target) == [(1, 1)]
    assert transfer.stop_reason == "no_gain"

    # with restart, the portfolio phase continues with the next best configurations
    transfer = TransferWarmStart([source], searchspace, "time", options=dict(restart=True))
    evaluated = run_phase(transfer, target, max_evaluations=4)
    assert evaluated[0] == (1, 1)
    assert set(evaluated[1:3]) == {(1, 2), (2, 1)}
    assert len(set(evaluated)) == 4
    assert transfer.num_restarts == 3

    # until all candidates have been evaluated
    transfer = TransferWarmStart([source], searchspace, "time", options=dict(restart=True))
    assert len(run_phase(transfer, target, max_evaluations=1000)) == searchspace.size
    assert transfer.stop_reason == "no_gain"


# --------------------------------------------------------------------------------------------------------------------
# hand-over through the search space
# --------------------------------------------------------------------------------------------------------------------


def test_random_references():
    searchspace = make_searchspace()
    sources = [make_source(searchspace, lambda x, y: x + 0.1 * y), make_source(searchspace, lambda x, y: x + 0.2 * y)]
    options = dict(reference_interval=2, theta=0.99, restart=True)

    # related target: the selected configurations beat the random references, so the null source loses weight
    transfer = TransferWarmStart(sources, searchspace, "time", options=options)
    target = make_source(searchspace, lambda x, y: x + 0.1 * y)
    first = transfer.next()
    assert first == (1, 1)
    transfer.update(first, target[config_key(first)])
    assert transfer.ranking_losses[0] == 0.5
    reference = transfer.next()
    assert reference != first and transfer._pending_reference == reference
    transfer.update(reference, target[config_key(reference)])
    assert transfer._history == [(target[config_key(first)], False), (target[config_key(reference)], True)]
    # one pair that the null source loses, shrunk by the pseudo-count of two
    assert transfer.ranking_losses[0] == pytest.approx((1 + 1) / (2 + 1))
    assert transfer.null_weight < 1 / 3
    evaluated = run_phase(transfer, target, max_evaluations=6)
    assert len(set(evaluated + [first, reference])) == 8
    assert [is_reference for _, is_reference in transfer._history] == [False, True] * 4

    # target on which what the sources consider best is worst: the references win and the null source takes over
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(reference_interval=2, tolerance=0.0))
    unrelated = make_source(searchspace, lambda x, y: 100 - x - 0.1 * y)
    evaluated = run_phase(transfer, unrelated)
    assert transfer.stop_reason == "null_source"
    assert len(evaluated) <= 6
    assert transfer.ranking_losses[0] < 0.5 < transfer.ranking_losses[1]

    # references are evaluated by default, every second evaluation
    assert default_transfer_options["reference_interval"][1] == 2
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(theta=0.99, restart=True))
    run_phase(transfer, target, max_evaluations=4)
    assert [is_reference for _, is_reference in transfer._history] == [False, True, False, True]

    # without references and for the static portfolio nothing changes, and invalid intervals are rejected
    for options in (dict(reference_interval=None), dict(reference_interval=0), dict(adaptive=False)):
        transfer = TransferWarmStart(sources, searchspace, "time", options=options)
        run_phase(transfer, target)
        assert transfer.ranking_losses[0] == 0.5
        assert not any(is_reference for _, is_reference in transfer._history)
    for invalid in (1, -2, 2.5, True):
        with pytest.raises(ValueError):
            TransferWarmStart(sources, searchspace, "time", options=dict(reference_interval=invalid))

    # the position of the first reference can be set separately
    options = dict(reference_interval=3, reference_first=2, theta=0.99, restart=True)
    transfer = TransferWarmStart(sources, searchspace, "time", options=options)
    run_phase(transfer, target, max_evaluations=9)
    assert [i + 1 for i, (_, is_reference) in enumerate(transfer._history) if is_reference] == [2, 5, 8]
    for invalid in (1, 0, 2.5):
        with pytest.raises(ValueError):
            TransferWarmStart(sources, searchspace, "time", options=dict(reference_interval=3, reference_first=invalid))


def test_adaptive_reference_schedule():
    searchspace = make_searchspace()
    sources = [make_source(searchspace, lambda x, y: x + 0.1 * y), make_source(searchspace, lambda x, y: x + 0.2 * y)]
    options = dict(reference_schedule="adaptive", reference_median_first=True, theta=0.99, restart=True)

    # the first reference is the configuration closest to the median on all sources, not a random one
    transfer = TransferWarmStart(sources, searchspace, "time", options=options)
    median = transfer._median_reference()
    for values in sources:
        ordered = sorted(values.values())
        position = ordered.index(values[config_key(median)]) / (len(ordered) - 1)
        assert abs(position - 0.5) <= 0.1

    # related target: the selected configurations beat the reference, after which references are rare
    target = make_source(searchspace, lambda x, y: x + 0.1 * y)
    evaluated = run_phase(transfer, target, max_evaluations=10)
    kinds = [is_reference for _, is_reference in transfer._history]
    assert evaluated[1] == median and kinds[:2] == [False, True]
    assert sum(kinds) < 5  # fewer than with a reference every second evaluation
    assert transfer.null_weight < 1 / 3

    # with reference_median_first off, the first reference is a random configuration
    seen = set()
    for _ in range(10):
        transfer = TransferWarmStart(sources, searchspace, "time", options=dict(options, reference_median_first=False))
        transfer.update(transfer.next(), 1.0)
        seen.add(transfer.next())
    assert len(seen) > 1

    # target on which what the sources consider best is worst: the phase ends right after the first comparison
    options = dict(reference_schedule="adaptive", reference_median_first=True, tolerance=0.0)
    transfer = TransferWarmStart(sources, searchspace, "time", options=options)
    evaluated = run_phase(transfer, make_source(searchspace, lambda x, y: 100 - x - 0.1 * y))
    assert transfer.stop_reason == "null_source"
    assert len(evaluated) == 2

    # the weights of the sources can be kept fixed when selecting
    fixed = TransferWarmStart(sources, searchspace, "time", options=dict(reweight_sources=False, restart=True))
    run_phase(fixed, target, max_evaluations=4)
    assert not np.allclose(fixed.weights[1:], fixed._priors[1:] / fixed._priors.sum())
    assert np.allclose(fixed.gains()[~fixed._selected] >= 0, True)

    with pytest.raises(ValueError, match="reference_schedule"):
        TransferWarmStart(sources, searchspace, "time", options=dict(reference_schedule="sometimes"))


def test_random_references_when_tuning(vector_add):
    results, env = tune(
        vector_add,
        "genetic_algorithm",
        dict(
            max_fevals=14,
            popsize=6,
            transfer_sources=make_sources(),
            transfer_options=dict(reference_interval=3, max_evaluations=6, theta=0.99),
        ),
    )
    info = env["transfer_warm_start"]
    assert [step["reference"] for step in info["steps"]][:3] == [False, False, True]
    assert sum(step["reference"] for step in info["steps"]) == len(info["steps"]) // 3


def test_source_subset_and_shuffle():
    searchspace = make_searchspace()
    funcs = [lambda x, y: x + y, lambda x, y: 10 - x + y, lambda x, y: x * y, lambda x, y: abs(x - 3) + y + 1]
    sources = [make_source(searchspace, f) for f in funcs]

    # every combination of two of the four sources is used once, in the order of itertools.combinations
    expected = [[f"source_{i}" for i in c] for c in itertools.combinations(range(4), 2)]
    found = []
    for index in range(len(expected)):
        transfer = TransferWarmStart(sources, searchspace, "time", options=dict(source_subset=[2, index]))
        assert transfer.num_sources == 2
        found.append(transfer.source_names)
    assert found == expected
    # the combination wraps around, and with at least as many sources as there are, all are used
    assert TransferWarmStart(sources, searchspace, "time", options=dict(source_subset=[2, 6])).source_names == found[0]
    assert TransferWarmStart(sources, searchspace, "time", options=dict(source_subset=[7, 3])).num_sources == 4
    # priors follow the subset
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(source_subset=[1, 2], priors=[1, 1, 6, 1]))
    assert transfer.source_names == ["source_2"]
    assert transfer.source_weights["source_2"] == pytest.approx(0.5)
    for invalid in (3, [0, 0], [2, -1], ["a", 1]):
        with pytest.raises(ValueError):
            TransferWarmStart(sources, searchspace, "time", options=dict(source_subset=invalid))

    # shuffling keeps the objective values of a source but re-assigns them to its configurations, reproducibly
    plain = TransferWarmStart(sources, searchspace, "time")
    shuffled = TransferWarmStart(sources, searchspace, "time", options=dict(shuffle_sources=1))
    again = TransferWarmStart(sources, searchspace, "time", options=dict(shuffle_sources=1))
    other = TransferWarmStart(sources, searchspace, "time", options=dict(shuffle_sources=2))
    assert np.array_equal(shuffled._cost, again._cost)
    assert not np.array_equal(shuffled._cost, plain._cost)
    assert not np.array_equal(shuffled._cost, other._cost)
    assert np.array_equal(np.sort(shuffled._cost, axis=1), np.sort(plain._cost, axis=1))


def test_incomplete_sources(tmp_path):
    searchspace = make_searchspace()
    sources = [make_source(searchspace, lambda x, y: x + y), make_source(searchspace, lambda x, y: 10 - x + y)]
    size = len(searchspace.list)

    # the first configurations of each source, in the order in which they are stored
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(truncate_sources=4))
    first = {config_key(c) for c in searchspace.list[:4]}
    assert {config_key(c) for c in transfer.candidates} == first
    assert np.isfinite(transfer._cost).sum() == 2 * 4

    # a random subsample per source, different between sessions
    subsamples = []
    for _ in range(5):
        transfer = TransferWarmStart(sources, searchspace, "time", options=dict(subsample_sources=5))
        assert (np.isfinite(transfer._cost).sum(axis=1) == 5).all()
        assert 5 <= len(transfer.candidates) <= 10
        subsamples.append(tuple(transfer.candidates))
        evaluated = run_phase(transfer, sources[0])
        assert len(evaluated) > 0
    assert len(set(subsamples)) > 1
    # more than there is uses everything
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(subsample_sources=10 * size))
    assert len(transfer.candidates) == size
    for option in ("truncate_sources", "subsample_sources"):
        for invalid in (0, 2.5, True):
            with pytest.raises(ValueError):
                TransferWarmStart(sources, searchspace, "time", options={option: invalid})

    # files derived from the cache file of the session are left out, as is the cache file itself
    from kernel_tuner.transfer import resolve_sources

    (tmp_path / "traces").mkdir()
    for name in ("A.json", "B.json", "traces/A.trace0.json", "traces/B.trace0.json", "traces/AB.trace0.json"):
        (tmp_path / name).write_text("{}")
    resolved = resolve_sources(["{cache_dir}/*.json", "{cache_dir}/traces/*.json"], tmp_path / "A.json")
    assert [Path(r).name for r in resolved] == ["B.json", "AB.trace0.json", "B.trace0.json"]


def test_gaussian_copula_selection():
    searchspace = make_searchspace(num_x=20, num_y=10)
    # both sources are best for small x and large y, with a little disagreement
    sources = [
        make_source(searchspace, lambda x, y: x - y + 20),
        make_source(searchspace, lambda x, y: 1.5 * x - y + 20 if (x, y) != (1, 10) else None),
    ]
    np.random.seed(0)
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(selection="gaussian_copula"))
    evaluated = run_phase(transfer, sources[0], max_evaluations=20)
    assert len(evaluated) == 20
    assert len(set(evaluated)) == 20
    assert all(searchspace.is_param_config_valid(c) for c in evaluated)
    # the samples come from the region of the best configurations of the sources
    xs, ys = np.array(evaluated).T
    assert xs.mean() < 8 and ys.mean() > 5
    costs = [sources[0][config_key(c)] for c in evaluated]
    assert np.mean(costs) < np.mean(list(sources[0].values())) - 3
    # different samples in another session, and a narrower quantile concentrates the samples
    np.random.seed(1)
    other = TransferWarmStart(sources, searchspace, "time", options=dict(selection="gaussian_copula"))
    assert run_phase(other, sources[0], max_evaluations=20) != evaluated
    narrow = TransferWarmStart(
        sources, searchspace, "time", options=dict(selection="gaussian_copula", copula_quantile=0.05)
    )
    narrow_costs = [sources[0][config_key(c)] for c in run_phase(narrow, sources[0], max_evaluations=8)]
    assert np.mean(narrow_costs) < np.mean(costs)
    with pytest.raises(ValueError):
        TransferWarmStart(sources, searchspace, "time", options=dict(selection="gaussian_copula", copula_quantile=0))


def test_selection_alternatives():
    searchspace = make_searchspace()
    # three sources: two that prefer a small x and one that prefers a large x; y matters little
    sources = [
        make_source(searchspace, lambda x, y: x + 0.1 * y),
        make_source(searchspace, lambda x, y: x + 0.2 * y),
        make_source(searchspace, lambda x, y: 10 - x + 0.1 * y),
    ]
    target = make_source(searchspace, lambda x, y: x + 0.1 * y)

    # top per source: the optimum of each source first, in the order of the sources, without duplicates
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(selection="top_per_source"))
    evaluated = run_phase(transfer, target, max_evaluations=5)
    assert evaluated[0] == (1, 1) and evaluated[1] == (6, 1)
    assert len(set(evaluated)) == 5

    # nearest source: by position, by name, and by default the most central source (not the deviating third one)
    options = dict(selection="nearest_source", nearest_source=2)
    transfer = TransferWarmStart(sources, searchspace, "time", options=options)
    assert run_phase(transfer, target, max_evaluations=3) == [(6, 1), (6, 2), (6, 3)]
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(selection="nearest_source"))
    assert transfer.nearest_source in (0, 1)
    assert run_phase(transfer, target, max_evaluations=2)[0] == (1, 1)
    transfer = TransferWarmStart(
        sources, searchspace, "time", options=dict(selection="nearest_source", nearest_source="source_1")
    )
    assert transfer.nearest_source == 1
    for invalid in (5, "nothing", 1.5):
        with pytest.raises(ValueError):
            options = dict(selection="nearest_source", nearest_source=invalid)
            TransferWarmStart(sources, searchspace, "time", options=options)

    # most portable: maximizes the harmonic mean of the efficiency, and skips what failed on any source
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(selection="most_portable"))
    first = run_phase(transfer, target, max_evaluations=1)[0]
    eff = transfer._efficiency
    harmonic = len(sources) / np.sum(1.0 / eff, axis=0)
    assert transfer.candidates[int(np.argmax(harmonic))] == first
    failing = dict(sources[0])
    failing[config_key(first)] = None
    transfer = TransferWarmStart([failing] + sources[1:], searchspace, "time", options=dict(selection="most_portable"))
    assert first not in run_phase(transfer, target)

    # random: does not use the sources, never repeats, and ends when the search space is exhausted
    transfer = TransferWarmStart(sources, searchspace, "time", options=dict(selection="random"))
    evaluated = run_phase(transfer, target)
    assert len(evaluated) == len(set(evaluated)) == searchspace.size
    assert transfer.stop_reason == "exhausted"

    with pytest.raises(ValueError):
        TransferWarmStart(sources, searchspace, "time", options=dict(selection="unknown"))


@pytest.mark.parametrize("selection", ["random", "nearest_source", "most_portable", "top_per_source"])
def test_selection_alternatives_when_tuning(vector_add, selection):
    sources = make_sources()
    results, env = tune(
        vector_add,
        "genetic_algorithm",
        dict(
            max_fevals=12,
            popsize=6,
            transfer_sources=sources,
            transfer_options=dict(selection=selection, max_evaluations=4),
        ),
    )
    info = env["transfer_warm_start"]
    assert info["selection"] == selection
    assert info["num_evaluations"] == 4 and info["stop_reason"] == "max_evaluations"
    assert ("nearest_source" in info) == (selection == "nearest_source")
    assert len(results) >= 4


def test_searchspace_warm_start_configs():
    searchspace = make_searchspace()
    assert searchspace.get_warm_start_best() is None
    assert searchspace.get_warm_start_configs() == []
    assert len(searchspace.get_random_sample(4)) == 4

    warm_start = [(3, 2), (1, 1), (6, 3)]
    searchspace.set_warm_start_configs(warm_start)
    assert searchspace.get_warm_start_configs() == warm_start

    # the warm start configurations are handed out first and only once, supplemented with random configurations
    sample = searchspace.get_random_sample(2)
    assert sample == warm_start[:2]
    sample = searchspace.get_random_sample(5)
    assert sample[0] == (6, 3)
    assert len(sample) == 5 and len(set(sample)) == 5
    assert all(searchspace.is_param_config_valid(c) for c in sample)
    assert searchspace.get_warm_start_configs() == warm_start

    # the best configuration is the starting point, and is then not handed out again
    searchspace.set_warm_start_configs(warm_start)
    assert searchspace.get_warm_start_best() == (3, 2)
    assert searchspace.get_random_sample(2) == [(1, 1), (6, 3)]
    assert searchspace.get_warm_start_best() == (3, 2)

    with pytest.raises(ValueError):
        searchspace.set_warm_start_configs([(100, 100)])


# --------------------------------------------------------------------------------------------------------------------
# integration with tune_kernel, in simulation mode
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def vector_add():
    kernel_string = """
    __global__ void vector_add(float *c, float *a, float *b, int n) {
        int i = blockIdx.x * block_size_x + threadIdx.x;
        if (i<n) {
            c[i] = a[i] + b[i];
        }
    }
    """
    size = 100
    a = np.random.randn(size).astype(np.float32)
    b = np.random.randn(size).astype(np.float32)
    c = np.zeros_like(b)
    n = np.int32(size)
    args = [c, a, b, n]
    tune_params = dict()
    tune_params["block_size_x"] = [128 + 64 * i for i in range(15)]
    tune_params["test_string"] = ["alg_1", "alg_2"]
    tune_params["test_single"] = [15]
    tune_params["test_bool"] = [True, False]
    tune_params["test_mixed"] = ["test", 1, True, 2.45]
    return ["vector_add", kernel_string, size, args, tune_params]


restrictions = ["test_string == 'alg_2'", "test_bool == True", "test_mixed == 2.45"]


def target_cache():
    with open(cache_filename) as f:
        return json.load(f)["cache"]


def make_sources():
    """Three earlier sessions on the search space of the test cache file: one equal to the target and two others."""
    cache = target_cache()
    rng = np.random.default_rng(0)
    equal = {key: entry["time"] for key, entry in cache.items()}
    shuffled = dict(zip(cache.keys(), rng.permutation(list(equal.values())).tolist()))
    partial = [dict(entry) for entry in list(cache.values())[:5]]  # as a list of results
    return [equal, shuffled, partial]


def tune(vector_add, strategy, strategy_options, cache=cache_filename, **kwargs):
    return kernel_tuner.tune_kernel(
        *vector_add,
        restrictions=kwargs.pop("restrictions", restrictions),
        strategy=strategy,
        strategy_options=strategy_options,
        verbose=False,
        quiet=True,
        cache=cache,
        simulation_mode=True,
        **kwargs,
    )


def unique_valid_keys(results, tune_params):
    keys = []
    for result in results:
        key = ",".join(str(result[k]) for k in tune_params)
        if not isinstance(result.get("time"), InvalidConfig) and "__error__" not in result and key not in keys:
            keys.append(key)
    return keys


strategies = []
for s in strategy_map.keys():
    if s == "brute_force":
        continue
    elif "pyatf" in s.lower():
        strategies.append(pytest.param(s, marks=skip_if_no_pyatf))
    else:
        strategies.append(s)


@pytest.mark.parametrize("strategy", strategies)
def test_transfer_warm_start_with_every_strategy(vector_add, strategy):
    if strategy == "skopt":
        pytest.importorskip("skopt")
    options = dict(popsize=5, neighbor="adjacent")
    if hasattr(strategy_map[strategy], "_options"):
        options = {opt: val for opt, val in options.items() if opt in strategy_map[strategy]._options}
    options["max_fevals"] = 10
    options["transfer_sources"] = make_sources()
    options["transfer_options"] = dict(max_evaluations=3)

    cache = cache_filename
    local_restrictions = restrictions
    if strategy == "pyatf_strategies":
        # pyATF can't handle non-number tune parameters
        vector_add[-1] = {"block_size_x": [128 + 64 * i for i in range(15)]}
        local_restrictions = []
        cache = simple_cache_filename
        with open(simple_cache_filename) as f:
            options["transfer_sources"] = [{k: v["time"] for k, v in json.load(f)["cache"].items()}]
    tune_params = vector_add[-1]

    results, env = tune(vector_add, strategy, options, cache=cache, restrictions=local_restrictions)

    # the budget is respected, including the evaluations of the portfolio phase
    assert len(results) > 0
    assert len(unique_valid_keys(results, tune_params)) <= options["max_fevals"]

    # the portfolio phase comes first and is reported
    info = env["transfer_warm_start"]
    assert 1 <= info["num_evaluations"] <= 3
    assert info["stop_reason"] in ["max_evaluations", "no_gain", "null_source"]
    for step, result in zip(info["steps"], results):
        assert tuple(result[k] for k in tune_params) == tuple(step["config"])
        assert result["time"] == step["cost"]
    assert sum(info["source_weights"].values()) + info["null_weight"] == pytest.approx(1.0)

    # the first source is equal to the target, so its optimum is found within the portfolio phase
    optimum = min(r["time"] for r in results[: info["num_evaluations"]])
    with open(cache) as f:
        assert optimum == min(entry["time"] for entry in json.load(f)["cache"].values())


@pytest.mark.parametrize(
    "strategy",
    ["genetic_algorithm", "simulated_annealing", "greedy_ils", "greedy_mls", "diff_evo", "pso", "firefly_algorithm",
     "dual_annealing", "basinhopping", "minimize", "random_sample", "bayes_opt"],
)  # fmt: skip
def test_hand_over_starts_from_evaluated_configurations(vector_add, strategy):
    options = dict(popsize=5)
    options = {opt: val for opt, val in options.items() if opt in strategy_map[strategy]._options}
    options.update(max_fevals=12, transfer_sources=make_sources(), transfer_options=dict(max_evaluations=4))
    results, env = tune(vector_add, strategy, options)
    info = env["transfer_warm_start"]
    num_evaluations = info["num_evaluations"]
    assert num_evaluations >= 2
    portfolio = results[:num_evaluations]
    best = min(portfolio, key=lambda r: r["time"])

    # the first configuration that the strategy evaluates is the best configuration of the portfolio phase
    assert len(results) > num_evaluations
    assert results[num_evaluations]["block_size_x"] == best["block_size_x"]


def test_without_transfer_sources_nothing_changes(vector_add):
    results, env = tune(vector_add, "genetic_algorithm", dict(max_fevals=10, popsize=5))
    assert "transfer_warm_start" not in env
    assert len(results) > 0


def test_max_evaluations(vector_add):
    sources = make_sources()
    restart = dict(restart=True, adaptive=False)

    # by default the size of the population of the strategy
    _, env = tune(
        vector_add, "genetic_algorithm", dict(max_fevals=14, popsize=6, transfer_sources=sources, transfer_options=restart)
    )
    assert env["transfer_warm_start"]["max_evaluations"] == 6
    assert env["transfer_warm_start"]["num_evaluations"] == 6

    # never more than half of the budget
    _, env = tune(
        vector_add, "genetic_algorithm", dict(max_fevals=6, popsize=6, transfer_sources=sources, transfer_options=restart)
    )
    assert env["transfer_warm_start"]["max_evaluations"] == 3
    results, env = tune(
        vector_add,
        "simulated_annealing",
        dict(max_fevals=6, transfer_sources=sources, transfer_options=dict(max_evaluations=100, **restart)),
    )
    assert env["transfer_warm_start"]["num_evaluations"] == 3
    assert len(unique_valid_keys(results, vector_add[-1])) <= 6

    # without restart, the static portfolio ends when the sources are exhausted
    _, env = tune(
        vector_add,
        "genetic_algorithm",
        dict(max_fevals=14, transfer_sources=sources, transfer_options=dict(adaptive=False, max_evaluations=10)),
    )
    assert env["transfer_warm_start"]["stop_reason"] == "no_gain"
    assert env["transfer_warm_start"]["num_evaluations"] <= len(sources)


def test_transfer_sources_as_cache_files(vector_add, tmp_path):
    with open(cache_filename) as f:
        contents = json.load(f)
    # an earlier session in which block size 448 was by far the best
    for entry in contents["cache"].values():
        entry["time"] = 0.001 if entry["block_size_x"] == 448 else entry["time"] * 2
    source_file = tmp_path / "other_gpu.json"
    with open(source_file, "w") as f:
        json.dump(contents, f)

    for sources in [[source_file], [str(source_file)], str(source_file)]:
        results, env = tune(vector_add, "simulated_annealing", dict(max_fevals=5, transfer_sources=sources))
        assert results[0]["block_size_x"] == 448
        assert env["transfer_warm_start"]["sources"] == ["other_gpu.json"]


def test_sources_relative_to_cache_file(vector_add, tmp_path):
    """One set of sources for a folder of cache files of the same kernel, where each in turn is the target."""
    with open(cache_filename) as f:
        contents = json.load(f)
    names = ["gpu_a", "gpu_b", "gpu_c"]
    for i, name in enumerate(names):
        session = json.loads(json.dumps(contents))
        session["device_name"] = name
        for entry in session["cache"].values():
            # every GPU has its own best block size
            entry["time"] = 0.001 if entry["block_size_x"] == 256 + 64 * i else entry["time"]
        with open(tmp_path / f"{name}.json", "w") as f:
            json.dump(session, f)
        with gzip.open(tmp_path / f"{name}.json.gz", "wt") as f:
            json.dump(session, f)

    for sources in [["{cache_dir}/" + f"{name}.json" for name in names], "{cache_dir}/gpu_*.json", "{cache_dir}/*.json.gz"]:
        for name in names:
            options = dict(max_fevals=6, transfer_sources=sources, transfer_options=dict(adaptive=False))
            results, env = tune(vector_add, "simulated_annealing", options, cache=tmp_path / f"{name}.json")
            info = env["transfer_warm_start"]
            # the target itself is never a source, also not in compressed form
            assert len(info["sources"]) == 2
            assert not any(source.startswith(name) for source in info["sources"])
            # so the best configurations of the two other GPUs are evaluated, not necessarily that of the target
            own_best = 256 + 64 * names.index(name)
            portfolio = [r["block_size_x"] for r in results[: info["num_evaluations"]]]
            assert set(portfolio) == {256 + 64 * i for i in range(3)} - {own_best}

    # if the session itself is the only source, tuning continues without transfer
    with pytest.warns(UserWarning, match="No transfer sources"):
        results, env = tune(
            vector_add, "simulated_annealing", dict(max_fevals=6, transfer_sources="{cache_dir}/gpu_a.json*"), cache=tmp_path / "gpu_a.json"
        )
    assert env["transfer_warm_start"]["stop_reason"] == "no_sources"
    assert len(results) > 0


def test_unrelated_sources_end_portfolio_phase(vector_add):
    cache = target_cache()
    worst = max(entry["time"] for entry in cache.values())
    # two earlier sessions that rank all configurations in the opposite way of the target
    sources = [{key: worst - entry["time"] + 0.001 * (i + 1) for key, entry in cache.items()} for i in range(2)]
    options = dict(
        max_fevals=15,
        popsize=6,
        transfer_sources=sources,
        transfer_options=dict(max_evaluations=7, restart=True, tolerance=0.0),
    )
    results, env = tune(vector_add, "genetic_algorithm", options)
    info = env["transfer_warm_start"]
    assert info["stop_reason"] == "null_source"
    assert info["num_evaluations"] < 7
    assert info["null_weight"] > 0.5
    # the strategy continues with the remaining budget
    assert len(unique_valid_keys(results, vector_add[-1])) > info["num_evaluations"]


def test_budget_exhausted_during_warm_start(vector_add, monkeypatch):
    # when the budget ends during or directly after the portfolio phase, some strategies raise on their first
    # evaluation: the results of the portfolio phase must then still be returned
    from kernel_tuner.strategies import simulated_annealing
    from kernel_tuner.util import StopCriterionReached

    def out_of_budget(searchspace, runner, tuning_options):
        raise StopCriterionReached("time limit exceeded")

    monkeypatch.setattr(simulated_annealing, "tune", out_of_budget)
    results, env = tune(vector_add, "simulated_annealing", dict(max_fevals=10, transfer_sources=make_sources()))
    assert len(results) == env["transfer_warm_start"]["num_evaluations"] > 0
    # without a warm start the behaviour is unchanged
    with pytest.raises(StopCriterionReached):
        tune(vector_add, "simulated_annealing", dict(max_fevals=10))


def test_invalid_use(vector_add):
    with pytest.raises(ValueError):
        tune(vector_add, "genetic_algorithm", dict(max_fevals=10, transfer_sources=make_sources(), transfer_options=dict(k=3)))
    with pytest.raises(ValueError):
        tune(
            vector_add,
            "nsga2",
            dict(max_fevals=10, transfer_sources=make_sources()),
            objective=["time", "benchmark_time"],
            objective_higher_is_better=[False, False],
        )


def test_source_with_other_objective(tmp_path):
    from kernel_tuner.transfer import resolve_sources

    searchspace = make_searchspace()
    # time and energy disagree: the fastest configuration has x = 6, the most efficient x = 1
    entries = {}
    for x, y in searchspace.list:
        entries[config_key((x, y))] = dict(x=x, y=y, time=10.0 - x + 0.1 * y, energy=float(x) + 0.1 * y)
    cachefile = tmp_path / "A100.json"
    cachefile.write_text(json.dumps(dict(tune_params_keys=["x", "y"], cache=entries)))
    other = tmp_path / "A4000.json"
    other.write_text(json.dumps(dict(tune_params_keys=["x", "y"], cache=entries)))

    # the current session is left out for its own objective, but not as a source with another objective
    with_objective = dict(source="{cache_dir}/A100.json", objective="time")
    resolved = resolve_sources(["{cache_dir}/*.json", with_objective], cachefile, "energy")
    assert resolved == [str(other), dict(source=str(cachefile), objective="time")]
    # a source that is given with the objective of the target is an ordinary source
    same = dict(source=str(cachefile), objective="energy")
    assert resolve_sources([same, str(other)], cachefile, "energy") == [str(other)]
    with pytest.raises(ValueError):
        resolve_sources([dict(source=str(other), objective="time", weight=2)], cachefile, "energy")

    options = dict(adaptive=False, reference_interval=None)
    transfer = TransferWarmStart([str(other)], searchspace, "energy", options=options)
    assert transfer.next() == (1, 1)
    transfer = TransferWarmStart([dict(source=str(other), objective="time")], searchspace, "energy", options=options)
    assert transfer.source_names == ["A4000.json:time"]
    assert transfer.next() == (6, 1)
    # both: the first configurations are the best of each
    transfer = TransferWarmStart(resolved, searchspace, "energy", options=options)
    assert transfer.source_names == ["A4000.json", "A100.json:time"]
    first = set()
    for _ in range(2):
        config = transfer.next()
        first.add(config)
        transfer.update(config, entries[config_key(config)]["energy"])
    assert first == {(1, 1), (6, 1)}
    # sources given as results or dictionaries
    results = list(entries.values())
    transfer = TransferWarmStart([dict(source=results, objective="time")], searchspace, "energy", options=options)
    assert transfer.next() == (6, 1)
