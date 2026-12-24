"""Transfer warm start: let any optimization algorithm start from the results of earlier tuning sessions.

The results of earlier tuning sessions of the same kernel (the *sources*, for example cache files obtained on other
GPUs or with other inputs) are used to select the first configurations that are evaluated in a new tuning session
(the *target*). This happens in a *portfolio phase* of at most ``max_evaluations`` evaluations, which takes the place
of the initial sample of the optimization algorithm. After that, the evaluated configurations are handed over to the
optimization algorithm, which continues as usual with the remaining budget.

In each step of the portfolio phase, the configuration is selected that adds the most to what the already evaluated
configurations achieve on the sources, weighted by how relevant each source appears to be for the target. The
relevance of a source is determined from how well it ranks the configurations that have been evaluated on the target
so far. Every second evaluation is a random configuration instead, which serves as a reference: when random
configurations perform better on the target than those selected from the sources, the *null source*, which represents
the case that none of the sources are related to the target, gains weight and ends the portfolio phase early.

The transfer warm start is enabled by passing ``transfer_sources`` in the ``strategy_options`` of ``tune_kernel``,
and works with every strategy:

.. code-block:: python

    tune_kernel(..., strategy="genetic_algorithm",
                strategy_options=dict(max_fevals=200, transfer_sources=["cache_A100.json", "cache_A6000.json"]))

Optionally, ``transfer_options`` can be passed in the ``strategy_options`` as well, see ``default_transfer_options``.

Sources that are given as paths may contain wildcards (``*``) and the placeholder ``{cache_dir}``, which stands for the
folder of the cache file of the current session. A session is never its own source: if the cache file of the current
session is among the sources, it is left out. This makes it possible to use the same ``transfer_sources`` for a
collection of cache files of the same kernel, where each in turn is the target (e.g. when simulating):

.. code-block:: python

    strategy_options=dict(transfer_sources=["{cache_dir}/A100.json", "{cache_dir}/A4000.json"])

A source can also be an earlier session in which another objective was optimized, such as the execution time where the
current session minimizes the energy consumption. Such a source is given with its objective:

.. code-block:: python

    strategy_options=dict(transfer_sources=["cache_A100.json", dict(source="cache_A100.json", objective="time")])

The objective of a source is used in the same direction as that of the target (minimized or maximized). As only the
ranking of the configurations of a source is used, the objectives do not need to have the same unit or scale.
"""

import glob
import itertools
import logging
import math
from pathlib import Path
from warnings import warn

import numpy as np

from kernel_tuner import util
from kernel_tuner.searchspace import Searchspace

#: The options that can be set with ``strategy_options["transfer_options"]``, with their description and default.
default_transfer_options = dict(
    max_evaluations=(
        "maximum number of evaluations in the portfolio phase. If None, the size of the initial sample or population "
        "of the strategy is used where known. Never more than half of max_fevals",
        None,
    ),
    adaptive=(
        "re-weight the sources after every evaluation on how well they rank the configurations evaluated so far. "
        "If False, all sources keep their prior weight (static portfolio)",
        True,
    ),
    eta=("temperature of the source weights: the higher, the faster sources that rank poorly lose weight", 10.0),
    theta=("the portfolio phase ends when the weight of the null source exceeds this threshold", 0.5),
    pseudo_count=(
        "number of pseudo-pairs that shrink the ranking loss of a source towards 1/2 when few pairs are available",
        2.0,
    ),
    tolerance=("relative difference in objective value below which two configurations are considered tied", 0.01),
    priors=("prior weight per source (list in the order of transfer_sources). If None, uniform", None),
    null_prior=("prior weight of the null source. If None, equal to the mean prior of the sources", None),
    restart=(
        "when no configuration adds anything on the sources anymore, continue with a new portfolio on the "
        "remaining configurations instead of ending the portfolio phase",
        False,
    ),
    reweight_sources=(
        "if False, the sources keep their prior weights when selecting configurations; the ranking losses are then "
        "only used to decide when to end the portfolio phase (through the weight of the null source)",
        True,
    ),
    reference_interval=(
        "every this many evaluations of the portfolio phase, a random configuration is evaluated instead of one that "
        "is selected from the sources (2: every second evaluation). These random references show whether the "
        "configurations selected from the sources are any better than random ones on the target: the more often a "
        "random reference is the better of the two, the more weight the null source receives, which ends the "
        "portfolio phase when the sources are unrelated to the target. The sources are also re-weighted on how they "
        "rank the references. If None or 0, or if adaptive is False, no references are evaluated and the null "
        "source has a fixed ranking loss of 1/2",
        2,
    ),
    reference_schedule=(
        "when the references are evaluated. 'interval': every reference_interval evaluations. 'adaptive': the first "
        "reference is evaluated at reference_first; after that, the share of the evaluations that goes to references "
        "is the weight of the null source, so that references become rare when the selected configurations beat "
        "them and frequent when they do not (a reference is due whenever the accumulated weight of the null source "
        "passes the next whole number)",
        "interval",
    ),
    reference_minimum=(
        "with the adaptive schedule, the number of references that are evaluated at the fixed interval before the "
        "weight of the null source takes over the schedule",
        1,
    ),
    reference_median_first=(
        "if True, the first reference is not a random configuration but the configuration that is closest to the "
        "median on all sources at once, which is a less noisy yardstick than a single random configuration",
        False,
    ),
    reference_first=(
        "the evaluation of the portfolio phase at which the first random reference is evaluated, counted from 1. "
        "If None, equal to reference_interval",
        None,
    ),
    selection=(
        "how the configurations of the portfolio phase are selected. 'portfolio' (default) is the transfer warm "
        "start. The others are simple alternatives without re-weighting, intended for comparison: 'random' "
        "(random configurations, the sources are not used), 'nearest_source' (the best configurations of one "
        "source, see nearest_source), 'most_portable' (the configurations with the highest harmonic mean of the "
        "efficiency over the sources), 'top_per_source' (the best configuration of each source, then the "
        "second best of each source, and so on), and 'gaussian_copula' (configurations sampled from a Gaussian "
        "copula that is fitted to the best configurations of the sources, see copula_quantile)",
        "portfolio",
    ),
    nearest_source=(
        "the source used by selection='nearest_source': its position in transfer_sources, or (part of) its file "
        "name. If None, the source with the highest mean rank correlation to the other sources is used",
        None,
    ),
    copula_quantile=(
        "the fraction of the valid configurations of each source, counted from the best, that the Gaussian copula "
        "of selection='gaussian_copula' is fitted to",
        0.3,
    ),
    source_subset=(
        "use only part of the sources, intended for studying the effect of the number of sources: [n, j] uses the "
        "j-th combination (counted from 0, in the order of itertools.combinations) of n of the sources. With n "
        "larger than the number of sources all sources are used, and j wraps around. If None, all sources are used",
        None,
    ),
    truncate_sources=(
        "intended for studying incomplete sources: use only the first this many configurations of each source, in "
        "the order in which they are stored (for a cache file, the order in which they were evaluated). If None, "
        "all configurations are used",
        None,
    ),
    subsample_sources=(
        "intended for studying incomplete sources: use only this many configurations of each source, drawn "
        "uniformly at random for every tuning session (after truncate_sources, if set). If None, all "
        "configurations are used",
        None,
    ),
    shuffle_sources=(
        "intended for studying sources that are unrelated to the target: when set to a whole number, the objective "
        "values of each source are randomly re-assigned to its configurations, with this number as the seed. If "
        "None, the sources are used as they are",
        None,
    ),
)

_selections = ("portfolio", "random", "nearest_source", "most_portable", "top_per_source", "gaussian_copula")

# names of strategy options that set the size of the initial sample or population, used for the default max_evaluations
_initial_sample_size_options = ("popsize", "pop_size", "num_particles", "pack_size", "num_initial", "B")
_fallback_max_evaluations = 10

# loaded source files by (path, modification time, objective, parameter names), as the same sources are typically
# used for many tuning sessions in the same process (e.g. when simulating)
_source_file_cache = {}
_source_file_cache_size = 32


def get_transfer_options(transfer_options: dict = None) -> dict:
    """Return the transfer options with the defaults filled in, raises a ValueError on unknown options."""
    transfer_options = dict(transfer_options or {})
    for key in transfer_options:
        if key not in default_transfer_options:
            raise ValueError(
                f"Unrecognized option {key} in transfer_options (allowed: {list(default_transfer_options.keys())})"
            )
    options = {key: transfer_options.get(key, default) for key, (_, default) in default_transfer_options.items()}
    if options["max_evaluations"] is not None and options["max_evaluations"] < 1:
        raise ValueError("transfer_options: max_evaluations must be at least 1")
    if options["eta"] < 0:
        raise ValueError("transfer_options: eta must be non-negative")
    if not 0 < options["theta"] <= 1:
        raise ValueError("transfer_options: theta must be in (0, 1]")
    if options["pseudo_count"] <= 0:
        raise ValueError("transfer_options: pseudo_count must be positive")
    if options["tolerance"] < 0:
        raise ValueError("transfer_options: tolerance must be non-negative")
    return options


def config_key(param_config) -> str:
    """The key of a parameter configuration, the same as is used in cache files."""
    return ",".join([str(v) for v in param_config])


def _objective_value(entry, objective: str):
    """The objective value of a cache entry or result as a float, or None if the configuration failed."""
    if isinstance(entry, dict):
        if "__error__" in entry:
            return None
        entry = entry.get(objective)
    if isinstance(entry, bool) or not isinstance(entry, (int, float, np.integer, np.floating)):
        return None
    value = float(entry)
    return value if math.isfinite(value) else None


def load_source(source, param_names: list, objective: str) -> dict:
    """Load the results of an earlier tuning session.

    :param source: one of: the path to a Kernel Tuner cache file (``.json`` or ``.json.gz``); the contents of such a
        file as a dictionary; a list of results as returned by ``tune_kernel``; or a dictionary that maps
        configuration keys (parameter values joined by commas) to objective values or results.
    :param param_names: the names of the tunable parameters of the target, in order.
    :param objective: the name of the objective.

    :returns: a dictionary that maps configuration keys to the objective value, or None for failed configurations.
    :rtype: dict
    """
    param_names = list(param_names)
    if isinstance(source, (str, Path)):
        path = str(source)
        if not Path(path).is_file():
            raise ValueError(f"Transfer source {path} does not exist")
        cache_key = (str(Path(path).resolve()), Path(path).stat().st_mtime_ns, objective, tuple(param_names))
        if cache_key not in _source_file_cache:
            while len(_source_file_cache) >= _source_file_cache_size:
                _source_file_cache.pop(next(iter(_source_file_cache)))
            _source_file_cache[cache_key] = load_source(util.read_cache(path, open_cache=False), param_names, objective)
        return dict(_source_file_cache[cache_key])

    if isinstance(source, dict) and isinstance(source.get("cache"), dict):
        source_param_names = source.get("tune_params_keys")
        if source_param_names is not None and set(source_param_names) != set(param_names):
            raise ValueError(
                f"Transfer source has different tunable parameters ({list(source_param_names)}) than the "
                f"target ({param_names}); sources must be earlier tuning sessions on the same search space"
            )
        entries = source["cache"].items()
    elif isinstance(source, dict):
        entries = source.items()
    elif isinstance(source, (list, tuple)):
        entries = [(None, entry) for entry in source]
    else:
        raise ValueError(f"Unsupported type of transfer source: {type(source)}")

    values = {}
    for key, entry in entries:
        # build the key from the parameter values where possible, so the order of the parameters is that of the target
        if isinstance(entry, dict) and all(name in entry for name in param_names):
            key = config_key([entry[name] for name in param_names])
        elif key is None:
            raise ValueError("Results in a transfer source must contain the values of all tunable parameters")
        value = _objective_value(entry, objective)
        # when a configuration occurs more than once (e.g. in a list of results), keep the best valid value
        if key in values and values[key] is not None:
            continue
        values[key] = value
    return values


def _split_source(source):
    """Split a source into the source itself and its objective, which is None if it is that of the target.

    A source with an objective of its own is given as ``{"source": <source>, "objective": <name>}``: the results of an
    earlier session on the same search space in which another objective was optimized, for example the execution time
    where the target is the energy consumption.
    """
    if isinstance(source, dict) and "source" in source and "cache" not in source:
        unknown = set(source) - {"source", "objective"}
        if unknown:
            raise ValueError(f"Unknown keys in transfer source: {sorted(unknown)}")
        return source["source"], source.get("objective")
    return source, None


def _cache_identity(path) -> str:
    """A cache file and its compressed version are the same tuning session."""
    path = str(Path(path).resolve())
    for extension in (".gz", ".json"):
        if path.endswith(extension):
            path = path[: -len(extension)]
    return path


def _same_session(path, own_identity: str) -> bool:
    """Whether a source is the cache file of the current session or derived from it.

    Derived files are files in the folder of the cache file, or a folder below it, that are named after it with an
    additional suffix: for the cache file ``A100.json`` for example ``A100.part1.json`` or ``traces/A100.trace0.json``.
    """
    identity = _cache_identity(path)
    if identity == own_identity:
        return True
    own = Path(own_identity)
    return Path(identity).name.startswith(own.name + ".") and own.parent in Path(identity).parents


def resolve_sources(sources, cachefile=None, objective=None) -> list:
    """Resolve the transfer sources to a list: expands placeholders and wildcards, and leaves out the current session.

    :param sources: a source or list of sources, see ``load_source``. Paths may contain wildcards and ``{cache_dir}``.
        The cache file of the current session and files derived from it (see ``_same_session``) are left out. A source
        can be given with an objective of its own, as ``{"source": <source>, "objective": <name>}``. Such a source is
        only left out as the current session if its objective is that of the target.
    :param cachefile: the path to the cache file of the current session, if any.
    :param objective: the name of the objective of the target, if known.

    :returns: the list of sources, where paths are strings.
    :rtype: list
    """
    if isinstance(sources, (str, Path, dict)):
        sources = [sources]  # a single source
    own_identity = _cache_identity(cachefile) if cachefile else None
    resolved = []
    for given in sources:
        source, source_objective = _split_source(given)
        if source_objective is not None and source_objective == objective:
            source_objective = None  # the objective of the target: an ordinary source
        if not isinstance(source, (str, Path)):
            resolved.append(source if source_objective is None else dict(source=source, objective=source_objective))
            continue
        path = str(source)
        if "{cache_dir}" in path:
            if not cachefile:
                raise ValueError("Transfer sources with {cache_dir} require the tuning session to have a cache file")
            path = path.replace("{cache_dir}", str(Path(cachefile).resolve().parent))
        paths = sorted(glob.glob(path)) if glob.has_magic(path) else [path]
        for path in paths:
            if source_objective is not None:
                # another objective than that of the target, so also a valid source if it is of the current session
                entry = dict(source=path, objective=source_objective)
            elif own_identity is not None and _same_session(path, own_identity):
                logging.info("transfer source %s is (derived from) the cache file of this session, left out", path)
                continue
            else:
                entry = path
            if entry not in resolved:
                resolved.append(entry)
    return resolved


def efficiencies(values: np.ndarray, higher_is_better: bool = False) -> np.ndarray:
    """Normalize objective values to the efficiency in [0, 1]: the fraction of the best value that is achieved.

    Failed (inf) and missing (nan) configurations get an efficiency of zero.
    """
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    result = np.zeros(values.shape)
    if not valid.any():
        return result
    if higher_is_better:
        best = values[valid].max()
        if best > 0:
            result[valid] = np.clip(values[valid] / best, 0.0, 1.0)
    else:
        best = values[valid].min()
        if best > 0:
            result[valid] = np.clip(best / values[valid], 0.0, 1.0)
        else:
            # efficiency as a ratio is undefined for non-positive values, fall back to min-max scaling
            worst = values[valid].max()
            result[valid] = 1.0 if worst == best else (worst - values[valid]) / (worst - best)
    return result


def _order(a: float, b: float, tolerance: float) -> int:
    """Compare two costs (lower is better, inf is failed): -1 if a is better, 1 if b is better, 0 if tied."""
    a_failed, b_failed = not math.isfinite(a), not math.isfinite(b)
    if a_failed or b_failed:
        if a_failed and b_failed:
            return 0
        return 1 if a_failed else -1
    if abs(a - b) <= tolerance * min(abs(a), abs(b)):
        return 0
    return -1 if a < b else 1


class TransferWarmStart:
    """Selects the configurations of the portfolio phase and keeps track of the relevance of each source.

    The candidates are the configurations of the search space that occur in at least one source. This class does not
    evaluate anything by itself: use ``next()`` to get the next configuration and ``update()`` to report its result.
    """

    def __init__(self, sources, searchspace: Searchspace, objective: str, higher_is_better=False, options=None):
        """Create a transfer warm start.

        :param sources: the earlier tuning sessions, as a list of sources that are accepted by ``load_source``.
        :param searchspace: the search space of the target.
        :param objective: the name of the objective.
        :param higher_is_better: whether the objective is maximized.
        :param options: the transfer options, see ``default_transfer_options``.
        """
        self.options = get_transfer_options(options)
        self.objective = objective
        self.higher_is_better = bool(higher_is_better)

        sources = resolve_sources(sources, objective=objective)
        self.source_names = []
        for i, given in enumerate(sources):
            source, source_objective = _split_source(given)
            name = Path(str(source)).name if isinstance(source, (str, Path)) else f"source_{i}"
            self.source_names.append(name if source_objective is None else f"{name}:{source_objective}")
        if len(sources) == 0:
            raise ValueError("At least one transfer source is required")
        priors_option = self.options["priors"]
        subset = self.options["source_subset"]
        if subset is not None:
            try:
                subset_size, subset_index = (int(v) for v in subset)
            except (TypeError, ValueError):
                raise ValueError("transfer_options: source_subset must be [number of sources, combination]") from None
            if subset_size < 1 or subset_index < 0:
                raise ValueError("transfer_options: source_subset needs at least one source and a combination >= 0")
            if subset_size < len(sources):
                num_combinations = math.comb(len(sources), subset_size)
                chosen = next(
                    itertools.islice(
                        itertools.combinations(range(len(sources)), subset_size), subset_index % num_combinations, None
                    )
                )
                sources = [sources[i] for i in chosen]
                if priors_option is not None and len(priors_option) == len(self.source_names):
                    priors_option = [priors_option[i] for i in chosen]
                self.source_names = [self.source_names[i] for i in chosen]
        self.num_sources = len(sources)

        # load the sources and restrict them to the configurations of the target search space
        param_names = list(searchspace.tune_params.keys())
        archives = []
        for given in sources:
            source, source_objective = _split_source(given)
            archives.append(load_source(source, param_names, source_objective or objective))
        for option in ("truncate_sources", "subsample_sources"):
            size = self.options[option]
            if size is not None and (isinstance(size, bool) or int(size) != size or size < 1):
                raise ValueError(f"transfer_options: {option} must be a whole number of at least 1, or None")
        if self.options["truncate_sources"] is not None:
            archives = [dict(itertools.islice(a.items(), int(self.options["truncate_sources"]))) for a in archives]
        if self.options["subsample_sources"] is not None:
            rng = np.random.default_rng()
            for i, archive in enumerate(archives):
                size = int(self.options["subsample_sources"])
                if size < len(archive):
                    items = list(archive.items())
                    archives[i] = dict(items[j] for j in sorted(rng.choice(len(items), size=size, replace=False)))
        shuffle_seed = self.options["shuffle_sources"]
        if shuffle_seed is not None and shuffle_seed is not False:
            for i, archive in enumerate(archives):
                keys_sorted = sorted(archive.keys())
                order = np.random.default_rng([int(shuffle_seed), i]).permutation(len(keys_sorted))
                archives[i] = {key: archive[keys_sorted[j]] for key, j in zip(keys_sorted, order)}
        in_any_source = set().union(*[archive.keys() for archive in archives])
        self.candidates = [tuple(c) for c in searchspace.list if config_key(c) in in_any_source]
        keys = [config_key(c) for c in self.candidates]
        self._index = {key: i for i, key in enumerate(keys)}
        num_candidates = len(keys)

        # per source: cost (lower is better; inf if failed, nan if not in the source) and efficiency per candidate
        self._cost = np.full((self.num_sources, num_candidates), np.nan)
        self._efficiency = np.zeros((self.num_sources, num_candidates))
        for i, archive in enumerate(archives):
            for j, key in enumerate(keys):
                if key in archive:
                    value = archive[key]
                    self._cost[i, j] = np.inf if value is None else (-value if self.higher_is_better else value)
            raw = -self._cost[i] if self.higher_is_better else self._cost[i]
            self._efficiency[i] = efficiencies(raw, self.higher_is_better)
            if num_candidates > 0 and not np.isfinite(self._cost[i]).any():
                warn(f"Transfer source {self.source_names[i]} has no valid configurations in the target search space")

        # priors, with the null source at index 0
        priors = priors_option
        if priors is None:
            priors = np.ones(self.num_sources)
        priors = np.asarray(priors, dtype=float)
        if priors.shape != (self.num_sources,) or (priors < 0).any() or priors.sum() <= 0:
            raise ValueError("transfer_options: priors must be a non-negative weight for each source")
        null_prior = self.options["null_prior"]
        if null_prior is None:
            null_prior = priors.mean()
        if null_prior < 0:
            raise ValueError("transfer_options: null_prior must be non-negative")
        self._priors = np.concatenate(([null_prior], priors))
        if self._priors[0] / self._priors.sum() > self.options["theta"]:
            raise ValueError(
                "transfer_options: the prior weight of the null source exceeds theta, "
                "so the portfolio phase would end before the first evaluation"
            )

        # state
        self.evaluated = []  # (candidate index, cost on the target) in order of evaluation
        self._selected = np.zeros(num_candidates, dtype=bool)
        self._reference = np.zeros(self.num_sources)  # best efficiency of the evaluated configurations per source
        self._loss_sum = np.zeros(self.num_sources)
        self._num_pairs = np.zeros(self.num_sources)
        # random references: the null source loses a pair when the selected configuration beats the random one
        interval = self.options["reference_interval"]
        if interval is not None and (isinstance(interval, bool) or int(interval) != interval or interval < 0):
            raise ValueError("transfer_options: reference_interval must be a non-negative whole number or None")
        self._reference_interval = int(interval) if interval and self.options["adaptive"] else 0
        if self._reference_interval == 1:
            raise ValueError("transfer_options: reference_interval must be at least 2 (or None for no references)")
        first = self.options["reference_first"]
        if first is not None and (isinstance(first, bool) or int(first) != first or first < 2):
            raise ValueError("transfer_options: reference_first must be a whole number of at least 2, or None")
        self._reference_first = int(first) if first is not None else self._reference_interval
        if self.options["reference_schedule"] not in ("interval", "adaptive"):
            raise ValueError("transfer_options: reference_schedule must be 'interval' or 'adaptive'")
        self._reference_adaptive = self.options["reference_schedule"] == "adaptive" and self._reference_interval > 0
        self._reference_credit = 0.0  # accumulated weight of the null source since the last reference
        self._num_references = 0
        self._history = []  # (cost on the target, is a random reference) of every evaluation, in order
        self._pending_reference = None
        self._null_loss_sum = 0.0
        self._null_num_pairs = 0
        self.num_restarts = 0
        self.stop_reason = None
        self.weights = self._compute_weights()

        # alternatives to the portfolio that evaluate a fixed order of configurations
        self.selection = self.options["selection"]
        if self.selection not in _selections:
            raise ValueError(f"transfer_options: selection must be one of {_selections}, not '{self.selection}'")
        self._searchspace = searchspace
        self._random_selected = set()
        self.nearest_source = None
        self._fixed_order = None
        if self.selection in ("nearest_source", "most_portable", "top_per_source", "gaussian_copula"):
            self._fixed_order = self._compute_fixed_order()

    # ------------------------------------------------------------------------------------------------------------
    # relevance of the sources
    # ------------------------------------------------------------------------------------------------------------

    @property
    def ranking_losses(self) -> np.ndarray:
        """The ranking loss of each source (index 0 is the null source), shrunk towards 1/2 by the pseudo-count."""
        n0 = self.options["pseudo_count"]
        losses = (0.5 * n0 + self._loss_sum) / (n0 + self._num_pairs)
        null_loss = (0.5 * n0 + self._null_loss_sum) / (n0 + self._null_num_pairs)
        return np.concatenate(([null_loss], losses))

    @property
    def null_weight(self) -> float:
        """The weight of the null source."""
        return float(self.weights[0])

    @property
    def source_weights(self) -> dict:
        """The current weight of each source by name."""
        return dict(zip(self.source_names, [float(w) for w in self.weights[1:]]))

    def _compute_weights(self) -> np.ndarray:
        eta = self.options["eta"] if self.options["adaptive"] else 0.0
        unnormalized = self._priors * np.exp(-eta * self.ranking_losses)
        return unnormalized / unnormalized.sum()

    # ------------------------------------------------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------------------------------------------------

    def _find_nearest_source(self) -> int:
        """The index of the source for selection='nearest_source'."""
        choice = self.options["nearest_source"]
        if isinstance(choice, (int, np.integer)) and not isinstance(choice, bool):
            if not 0 <= choice < self.num_sources:
                raise ValueError(f"transfer_options: nearest_source {choice} is not a position in transfer_sources")
            return int(choice)
        if isinstance(choice, str):
            matches = [i for i, name in enumerate(self.source_names) if choice in name]
            if len(matches) != 1:
                raise ValueError(f"transfer_options: nearest_source '{choice}' matches {len(matches)} sources")
            return matches[0]
        if choice is not None:
            raise ValueError("transfer_options: nearest_source must be a position, a name or None")
        if self.num_sources == 1:
            return 0
        # the most central source: highest mean rank correlation with the other sources
        from scipy.stats import spearmanr

        means = np.zeros(self.num_sources)
        for i in range(self.num_sources):
            correlations = []
            for other in range(self.num_sources):
                both = np.isfinite(self._cost[i]) & np.isfinite(self._cost[other])
                if other == i or both.sum() < 3:
                    continue
                rho = spearmanr(self._cost[i, both], self._cost[other, both]).statistic
                correlations.append(0.0 if np.isnan(rho) else rho)
            means[i] = np.mean(correlations) if correlations else -1.0
        return int(np.argmax(means))

    def _compute_fixed_order(self) -> list:
        """The candidate indices in the order in which a selection other than the portfolio evaluates them."""
        if len(self.candidates) == 0:
            return []
        # per source: the candidates from best to worst (stable, so ties are in the order of the search space)
        ranked = [np.argsort(-self._efficiency[i], kind="stable") for i in range(self.num_sources)]
        if self.selection == "nearest_source":
            self.nearest_source = self._find_nearest_source()
            order = ranked[self.nearest_source]
            return [int(j) for j in order if self._efficiency[self.nearest_source, j] > 0]
        if self.selection == "most_portable":
            # harmonic mean of the efficiency over the sources (zero if a configuration fails on any source)
            eff = self._efficiency
            harmonic = self.num_sources / np.sum(1.0 / np.maximum(eff, 1e-300), axis=0)
            portable = np.where((eff > 0).all(axis=0), harmonic, 0.0)
            order = np.argsort(-portable, kind="stable")
            return [int(j) for j in order if portable[j] > 0]
        if self.selection == "gaussian_copula":
            return self._sample_gaussian_copula()
        # top_per_source: round-robin over the sources
        order, seen = [], set()
        for rank in range(len(self.candidates)):
            for i in range(self.num_sources):
                j = int(ranked[i][rank])
                if j not in seen and self._efficiency[i, j] > 0:
                    seen.add(j)
                    order.append(j)
        return order

    def _sample_gaussian_copula(self, size: int = 200) -> list:
        """Distinct candidate indices sampled from a Gaussian copula fitted to the best configurations of the sources.

        Follows the few-shot transfer of Randall et al. (2023): the copula is fitted to the best configurations of
        the sources (the top ``copula_quantile`` of each), where every tunable parameter has its empirical marginal
        distribution over its values and the dependence between parameters is the correlation of their normal
        scores. Samples that are not valid configurations of the search space are discarded.
        """
        from scipy.stats import norm

        quantile = self.options["copula_quantile"]
        if not 0 < quantile <= 1:
            raise ValueError("transfer_options: copula_quantile must be in (0, 1]")
        # the best configurations of each source, pooled
        pooled = []
        for i in range(self.num_sources):
            valid = np.flatnonzero(self._efficiency[i] > 0)
            if len(valid) > 0:
                best_first = valid[np.argsort(-self._efficiency[i, valid], kind="stable")]
                pooled.extend(best_first[: max(int(math.ceil(quantile * len(valid))), 1)])
        if len(pooled) == 0:
            return []
        # per parameter: the level (position among the values that occur in the candidates) of every candidate
        candidates = np.array(self.candidates, dtype=object)
        num_params = candidates.shape[1]
        values, levels = [], np.zeros((len(pooled), num_params), dtype=int)
        cdfs, scores = [], np.zeros((len(pooled), num_params))
        for d in range(num_params):
            try:
                ordered = sorted(set(candidates[:, d]))
            except TypeError:  # values that can not be compared are ordered by how often they occur, as in the paper
                counts = {}
                for value in candidates[pooled, d]:
                    counts[value] = counts.get(value, 0) + 1
                ordered = sorted(set(candidates[:, d]), key=lambda v: (-counts.get(v, 0), str(v)))
            position = {value: level for level, value in enumerate(ordered)}
            values.append(ordered)
            levels[:, d] = [position[value] for value in candidates[pooled, d]]
            cdf = np.cumsum(np.bincount(levels[:, d], minlength=len(ordered))) / len(pooled)
            cdfs.append(cdf)
            lower = np.concatenate(([0.0], cdf[:-1]))
            scores[:, d] = norm.ppf(np.clip((lower[levels[:, d]] + cdf[levels[:, d]]) / 2, 1e-6, 1 - 1e-6))
        # the dependence: correlation of the normal scores (parameters without variation are independent)
        correlation = np.eye(num_params)
        varying = np.flatnonzero(scores.std(axis=0) > 0)
        if len(varying) > 1 and len(pooled) > 2:
            correlation[np.ix_(varying, varying)] = np.corrcoef(scores[:, varying], rowvar=False)
        correlation = np.nan_to_num(correlation, nan=0.0) + 1e-9 * np.eye(num_params)
        np.fill_diagonal(correlation, 1.0 + 1e-9)

        order, seen = [], set()
        for _ in range(50):
            samples = np.random.multivariate_normal(np.zeros(num_params), correlation, size=4 * size)
            uniform = norm.cdf(samples)
            for row in uniform:
                sampled = [int(np.searchsorted(cdfs[d], row[d])) for d in range(num_params)]
                config = [values[d][min(level, len(values[d]) - 1)] for d, level in enumerate(sampled)]
                j = self._index.get(config_key(config))
                if j is not None and j not in seen:
                    seen.add(j)
                    order.append(j)
                    if len(order) >= size:
                        return order
        return order

    def _next_fixed(self):
        """The next configuration for a selection other than the portfolio."""
        if self.selection == "random":
            size = self._searchspace.size
            while len(self._random_selected) < size:
                config = tuple(self._searchspace.get_random_sample(1)[0])
                if config not in self._random_selected:
                    return config
            self.stop_reason = "exhausted"
            return None
        for j in self._fixed_order:
            if not self._selected[j]:
                return self.candidates[j]
        self.stop_reason = "exhausted"
        return None

    def _median_reference(self):
        """The configuration closest to the median on all sources at once, or None if no configuration is valid on all.

        Per source, the valid configurations are ranked and the rank is scaled to [0, 1]; the configuration with the
        smallest largest distance to 1/2 over the sources is returned.
        """
        valid = np.flatnonzero((self._efficiency > 0).all(axis=0))
        if len(valid) == 0:
            return None
        distance = np.zeros(len(valid))
        for i in range(self.num_sources):
            ranks = np.argsort(np.argsort(self._efficiency[i, valid], kind="stable"), kind="stable")
            distance = np.maximum(distance, np.abs(ranks / max(len(valid) - 1, 1) - 0.5))
        distance[self._selected[valid]] = np.inf
        return self.candidates[int(valid[int(np.argmin(distance))])]

    def _reference_due(self) -> bool:
        """Whether the next evaluation of the portfolio phase is a reference."""
        if not self._reference_interval:
            return False
        position = len(self._history) + 1 - self._reference_first
        if not self._reference_adaptive:
            return position >= 0 and position % self._reference_interval == 0
        if position < 0:
            return False
        if self._num_references < self.options["reference_minimum"]:
            return position >= self._num_references * self._reference_interval
        return self._reference_credit >= 1.0

    def _next_reference(self):
        """A reference configuration that has not been evaluated yet, or None if there is none."""
        if self._num_references == 0 and self.options["reference_median_first"]:
            config = self._median_reference()
            if config is not None and config not in self._random_selected:
                return config
        size = self._searchspace.size
        attempts = 0
        while len(self._random_selected) < size and attempts < 1000:
            config = tuple(self._searchspace.get_random_sample(1)[0])
            if config not in self._random_selected:
                return config
            attempts += 1
        return None

    def gains(self) -> np.ndarray:
        """The gain of each candidate: the weighted improvement over the evaluated configurations on the sources."""
        improvement = np.clip(self._efficiency - self._reference[:, None], 0.0, None)
        weights = self.weights[1:] if self.options["reweight_sources"] else self._priors[1:]
        gains = weights @ improvement
        gains[self._selected] = 0.0
        return gains

    def next(self):
        """Select the next configuration to evaluate on the target.

        :returns: the configuration, or None if the portfolio phase has ended. In that case ``stop_reason`` is set.
        :rtype: tuple or None
        """
        self.stop_reason = None
        if self.selection == "random":
            return self._next_fixed()
        if len(self.candidates) == 0:
            self.stop_reason = "no_candidates"
            return None
        if self.selection != "portfolio":
            return self._next_fixed()
        self._pending_reference = None
        stop = self.options["adaptive"] and self.null_weight > self.options["theta"]
        if self._reference_adaptive and stop:
            self.stop_reason = "null_source"
            return None
        if self._reference_due():
            reference = self._next_reference()
            if reference is not None:
                self._pending_reference = reference
                self._num_references += 1
                self._reference_credit = max(self._reference_credit - 1.0, 0.0)
                return reference
        if stop:
            self.stop_reason = "null_source"
            return None
        self._reference_credit += self.null_weight
        gains = self.gains()
        best = int(np.argmax(gains))
        if gains[best] <= 1e-12:
            # nothing adds to what has been evaluated: the sources are exhausted
            if not self.options["restart"] or self._selected.all() or not self._reference.any():
                self.stop_reason = "no_gain"
                return None
            # start a new portfolio on the configurations that have not been selected yet
            self._reference[:] = 0.0
            self.num_restarts += 1
            return self.next()
        return self.candidates[best]

    def update(self, param_config, cost: float):
        """Report the result of evaluating a configuration on the target.

        :param param_config: the evaluated configuration.
        :param cost: the cost on the target (lower is better, so the negated objective if it is maximized), or
            inf (or anything not finite) if the configuration failed.
        """
        self._random_selected.add(tuple(param_config))
        cost = float(cost) if cost is not None and math.isfinite(cost) else math.inf
        tolerance = self.options["tolerance"]

        # the null source: compare with every evaluation of the other kind (selected from the sources or random)
        is_reference = self._pending_reference is not None and tuple(param_config) == self._pending_reference
        self._pending_reference = None
        for other_cost, other_is_reference in self._history:
            if other_is_reference == is_reference:
                continue
            selected_cost, reference_cost = (other_cost, cost) if is_reference else (cost, other_cost)
            order = _order(selected_cost, reference_cost, tolerance)
            self._null_loss_sum += 1.0 if order == -1 else (0.5 if order == 0 else 0.0)
            self._null_num_pairs += 1
        self._history.append((cost, is_reference))

        key = config_key(param_config)
        if key not in self._index:
            self.weights = self._compute_weights()
            return  # not in any source, so it carries no information about the sources
        index = self._index[key]

        # compare with every configuration evaluated before, for every source that contains both
        for other_index, other_cost in self.evaluated:
            if other_index == index:
                continue
            target_order = _order(cost, other_cost, tolerance)
            for i in range(self.num_sources):
                a, b = self._cost[i, index], self._cost[i, other_index]
                if math.isnan(a) or math.isnan(b):
                    continue
                source_order = _order(a, b, tolerance)
                if target_order == 0 or source_order == 0:
                    self._loss_sum[i] += 0.5
                elif target_order != source_order:
                    self._loss_sum[i] += 1.0
                self._num_pairs[i] += 1

        self.evaluated.append((index, cost))
        self._selected[index] = True
        self._reference = np.maximum(self._reference, self._efficiency[:, index])
        self.weights = self._compute_weights()

    def static_portfolio(self, size: int = None) -> list:
        """The portfolio for the prior weights, which does not depend on the target. Does not change the state."""
        selected = np.zeros(len(self.candidates), dtype=bool)
        reference = np.zeros(self.num_sources)
        weights = self._priors[1:] / self._priors.sum()
        portfolio = []
        while size is None or len(portfolio) < size:
            gains = weights @ np.clip(self._efficiency - reference[:, None], 0.0, None)
            gains[selected] = 0.0
            if len(gains) == 0:
                break
            best = int(np.argmax(gains))
            if gains[best] <= 1e-12:
                break
            portfolio.append(self.candidates[best])
            selected[best] = True
            reference = np.maximum(reference, self._efficiency[:, best])
        return portfolio


def _default_max_evaluations(strategy, strategy_options) -> int:
    """The size of the initial sample or population of the strategy, if it can be determined."""
    strategy_defaults = getattr(strategy, "_options", None) or {}
    for name in _initial_sample_size_options:
        if name in strategy_options and isinstance(strategy_options[name], (int, np.integer)):
            return int(strategy_options[name])
    for name in _initial_sample_size_options:
        try:
            default = strategy_defaults[name][1]
        except (KeyError, IndexError, TypeError):
            continue
        if isinstance(default, (int, np.integer)) and not isinstance(default, bool):
            return int(default)
    return _fallback_max_evaluations


def run_transfer_warm_start(searchspace: Searchspace, runner, tuning_options, strategy=None):
    """Run the portfolio phase and prepare the hand-over to the optimization algorithm.

    The configurations are evaluated with the runner and count towards the tuning budget. The evaluated
    configurations are registered with the search space (``Searchspace.set_warm_start_configs``), so that the
    strategy receives them where it would otherwise use a random initial sample or starting point.

    :returns: the results of the evaluated configurations, and a dictionary with information on the portfolio phase.
    :rtype: list(dict()), dict()
    """
    # imported here to avoid a circular import
    from kernel_tuner.strategies.common import CostFunc

    strategy_options = tuning_options.strategy_options
    objectives = tuning_options.objective
    higher_is_better = tuning_options.objective_higher_is_better
    if isinstance(objectives, (list, tuple)):
        if len(objectives) != 1:
            raise ValueError("The transfer warm start supports a single objective only")
        objective, higher_is_better = objectives[0], higher_is_better[0]
    else:
        objective = objectives

    try:
        cachefile = tuning_options.cachefile
    except (KeyError, AttributeError):
        cachefile = None
    sources = resolve_sources(strategy_options["transfer_sources"], cachefile, objective)
    if len(sources) == 0:
        warn("No transfer sources other than the current session itself, continuing without transfer warm start")
        return [], dict(sources=[], num_evaluations=0, stop_reason="no_sources", steps=[])

    transfer = TransferWarmStart(
        sources,
        searchspace,
        objective,
        higher_is_better,
        strategy_options.get("transfer_options"),
    )

    max_evaluations = transfer.options["max_evaluations"]
    if max_evaluations is None:
        max_evaluations = _default_max_evaluations(strategy, strategy_options)
    budget = tuning_options.budget
    if budget.max_fevals is not None:
        max_evaluations = min(max_evaluations, max(budget.max_fevals // 2, 1))

    cost_func = CostFunc(searchspace, tuning_options, runner, snap=False, invalid_value=math.inf)
    steps = []
    stop_reason = "max_evaluations"
    try:
        while len(steps) < max_evaluations:
            param_config = transfer.next()
            if param_config is None:
                stop_reason = transfer.stop_reason
                break
            cost = cost_func(list(param_config), check_restrictions=False)
            transfer.update(param_config, cost)
            steps.append(
                dict(
                    config=param_config,
                    cost=cost,
                    null_weight=transfer.null_weight,
                    source_weights=transfer.source_weights,
                    reference=transfer._history[-1][1],
                )
            )
    except util.StopCriterionReached as e:
        stop_reason = "budget"
        logging.debug("tuning budget exhausted during the transfer warm start: %s", e)

    # hand-over: the valid evaluated configurations, best first
    valid = sorted([s for s in steps if math.isfinite(s["cost"])], key=lambda s: s["cost"])
    searchspace.set_warm_start_configs([s["config"] for s in valid])

    info = dict(
        sources=transfer.source_names,
        num_candidates=len(transfer.candidates),
        max_evaluations=max_evaluations,
        num_evaluations=len(steps),
        stop_reason=stop_reason,
        steps=steps,
        source_weights=transfer.source_weights,
        null_weight=transfer.null_weight,
        ranking_losses=dict(zip(transfer.source_names, [float(v) for v in transfer.ranking_losses[1:]])),
        options=transfer.options,
        selection=transfer.selection,
    )
    if transfer.nearest_source is not None:
        info["nearest_source"] = transfer.source_names[transfer.nearest_source]
    if tuning_options.get("verbose"):
        print(
            f"Transfer warm start: evaluated {len(steps)} configurations selected from {transfer.num_sources} "
            f"sources (stopped because of: {stop_reason}), source weights: {transfer.source_weights}"
        )
    return cost_func.results, info
