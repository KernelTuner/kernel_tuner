import re
import subprocess
import time
from warnings import warn

import numpy as np

from kernel_tuner.observers.observer import BenchmarkObserver, ContinuousObserver

try:
    import pynvml
except ImportError:
    pynvml = None


SUPPORTED_OBSERVABLES = [
    "power_readings",
    "nvml_power",
    "nvml_energy",
    "core_freq",
    "mem_freq",
    "temperature",
    "gr_voltage",
]

FIELD_TYPE_MAP = {
    "power_readings": list,
    "nvml_power": float,
    "nvml_energy": float,
    "core_freq": int,
    "mem_freq": int,
    "temperature": float,
    "gr_voltage": float,
}


class nvml:
    """Class that gathers the NVML functionality for one device."""

    def __init__(
        self, device_id=None, device_uuid=None, device_pci_bus=None, nvidia_smi_fallback=None, use_locked_clocks=False
    ):
        """Create object to control device using NVML."""
        # We set these first as __del__ checks these
        # and this __init__ may exceptions midway
        self.pwr_limit_default = None
        self.modified_clocks = False

        pynvml.nvmlInit()

        if device_id is not None:
            self.dev = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        elif device_uuid is not None:
            self.dev = pynvml.nvmlDeviceGetHandleByUUID(device_uuid)
        elif device_pci_bus is not None:
            self.dev = pynvml.nvmlDeviceGetHandleByPciBusId(device_pci_bus)

        self.id = pynvml.nvmlDeviceGetIndex(self.dev)
        self.uuid = pynvml.nvmlDeviceGetUUID(self.dev)
        self.pci_bus = pynvml.nvmlDeviceGetPciInfo_v3(self.dev).busId
        self.nvidia_smi = nvidia_smi_fallback or "nvidia-smi"

        if device_id is not None and self.id != device_id:
            raise ValueError(f"NVML device ID does not match requested device: {device_id} != {self.id}")

        # Some backends have UUID starting with "GPU-"
        if device_uuid is not None and self.uuid.removeprefix("GPU-") != device_uuid.removeprefix("GPU-"):
            raise ValueError(f"NVML device UUID does not match requested device: {device_uuid} != {self.uuid}")

        # lstrip is needed since some backends use leading zeros
        if device_pci_bus is not None and self.pci_bus.lstrip("0") != device_pci_bus.lstrip("0"):
            raise ValueError(f"NVML device PCI-bus does not match requested device: {device_pci_bus} != {self.pci_bus}")

        try:
            self.pwr_limit_default = pynvml.nvmlDeviceGetPowerManagementLimit(self.dev)
            self.pwr_constraints = pynvml.nvmlDeviceGetPowerManagementLimitConstraints(self.dev)
        except pynvml.NVMLError_NotSupported:
            # inverted range to make all range checks fail
            self.pwr_limit_default = None
            self.pwr_constraints = [1, 0]

        try:
            self._persistence_mode = pynvml.nvmlDeviceGetPersistenceMode(self.dev)
        except pynvml.NVMLError_NotSupported:
            self._persistence_mode = None

        try:
            # returns [isEnabled, isDefaultEnabled]
            self._auto_boost = pynvml.nvmlDeviceGetAutoBoostedClocksEnabled(self.dev)[0]
        except pynvml.NVMLError_NotSupported:
            self._auto_boost = None

        # gather info on clock defaults
        try:
            self.gr_clock_default = pynvml.nvmlDeviceGetDefaultApplicationsClock(self.dev, pynvml.NVML_CLOCK_GRAPHICS)
            self.mem_clock_default = pynvml.nvmlDeviceGetDefaultApplicationsClock(self.dev, pynvml.NVML_CLOCK_MEM)
        except pynvml.NVMLError_NotSupported:
            self.gr_clock_default = None
            self.mem_clock_default = None
        self.applications_gr_clock = self.gr_clock_default
        self.applications_mem_clock = self.mem_clock_default

        self.supported_mem_clocks = pynvml.nvmlDeviceGetSupportedMemoryClocks(self.dev)

        # gather the supported gr clocks for each supported mem clock into a dict
        self.supported_gr_clocks = {}
        for mem_clock in self.supported_mem_clocks:
            supported_gr_clocks = pynvml.nvmlDeviceGetSupportedGraphicsClocks(self.dev, mem_clock)
            self.supported_gr_clocks[mem_clock] = supported_gr_clocks

        # test whether locked gr clocks and mem clocks are supported
        self.use_locked_clocks = use_locked_clocks
        if use_locked_clocks:
            try:
                # try to set highest supported clocks
                mem_clock = self.supported_mem_clocks[0]
                gr_clock = self.supported_gr_clocks[mem_clock][0]
                self.locked_gr_clock = 0
                self.locked_mem_clock = 0
                self.set_clocks(mem_clock, gr_clock)
            except pynvml.NVMLError_NotSupported:
                # switch to using application clocks
                self.use_locked_clocks = False

    def __del__(self):
        try:
            self.restore_defaults()
        except ImportError:
            # ImportError happens when trying to reset clocks with
            # nvidia-smi-fallback while Python is shutting down
            # In this case clocks are reset using atexit, and we
            # can safely ignore the exception
            pass

    def restore_defaults(self):
        # try to restore to defaults
        if self.pwr_limit_default is not None:
            self.pwr_limit = self.pwr_limit_default
        if self.modified_clocks:
            self.reset_clocks()

    @property
    def pwr_state(self):
        """Get the Device current Power State."""
        return pynvml.nvmlDeviceGetPowerState(self.dev)

    @property
    def pwr_limit(self):
        """Control the power limit (may require permission), check pwr_constraints for the allowed range."""
        return pynvml.nvmlDeviceGetPowerManagementLimit(self.dev)

    @pwr_limit.setter
    def pwr_limit(self, new_limit):
        if not self.pwr_constraints[0] <= new_limit <= self.pwr_constraints[1]:
            raise ValueError(
                f"Power limit {new_limit} out of range [{self.pwr_constraints[0]}, {self.pwr_constraints[1]}]"
            )
        if new_limit == self.pwr_limit:
            return
        try:
            pynvml.nvmlDeviceSetPowerManagementLimit(self.dev, new_limit)
        except pynvml.NVMLError_NoPermission:
            if self.nvidia_smi:
                # nvidia-smi expects Watts rather than milliwatts
                new_limit_watt = int(new_limit / 1000.0)
                args = [
                    "sudo",
                    self.nvidia_smi,
                    "-i",
                    str(self.id),
                    "--power-limit=" + str(new_limit_watt),
                ]
                subprocess.run(args, check=True)

    @property
    def persistence_mode(self):
        """Control persistence mode (may require permission), 0 for disabled, 1 for enabled."""
        return self._persistence_mode

    @persistence_mode.setter
    def persistence_mode(self, new_mode):
        if new_mode not in [0, 1]:
            raise ValueError("Illegal value for persistence mode, should be either 0 or 1")
        if self.persistence_mode == new_mode:
            return
        try:
            pynvml.nvmlDeviceSetPersistenceMode(self.dev, new_mode)
            self._persistence_mode = pynvml.nvmlDeviceGetPersistenceMode(self.dev)
        except pynvml.NVMLError_NoPermission:
            args = [
                "sudo",
                self.nvidia_smi,
                "-pm",
                str(new_mode),
            ]
            subprocess.run(args, check=True)
            self._persistence_mode = pynvml.nvmlDeviceGetPersistenceMode(self.dev)

    def set_clocks(self, mem_clock, gr_clock):
        """Set the memory and graphics clock for this device (may require permission)."""
        mem_clock = min(self.supported_mem_clocks, key=lambda x: abs(x - mem_clock))
        if mem_clock not in self.supported_mem_clocks:
            raise ValueError("Illegal value for memory clock")
        if gr_clock not in self.supported_gr_clocks[mem_clock]:
            raise ValueError(
                f"Graphics clock incompatible with memory clock ({mem_clock}), compatible graphics clocks: {self.supported_gr_clocks[mem_clock]}"
            )

        # Check whether persistence mode is set. Without persistence mode, setting the clocks is not meaningful
        # I deliberately removed the try..except clause here, if setting persistence mode fails, setting the clocks should fail
        if self.persistence_mode != 1:
            self.persistence_mode = 1

        if self.use_locked_clocks:
            try:
                pynvml.nvmlDeviceSetGpuLockedClocks(self.dev, gr_clock, gr_clock)
                pynvml.nvmlDeviceSetMemoryLockedClocks(self.dev, mem_clock, mem_clock)
            except pynvml.NVMLError_NoPermission:
                if self.nvidia_smi:
                    args = ["sudo", self.nvidia_smi, "-i", str(self.id)]
                    command_set_mem_clocks = f"--lock-memory-clocks={str(mem_clock)},{str(mem_clock)}"
                    command_set_gpu_clocks = f"--lock-gpu-clocks={str(gr_clock)},{str(gr_clock)}"
                    subprocess.run(args + [command_set_gpu_clocks], check=True)
                    subprocess.run(args + [command_set_mem_clocks], check=True)
            self.locked_gr_clock = gr_clock
            self.locked_mem_clock = mem_clock
        else:
            try:
                pynvml.nvmlDeviceSetApplicationsClocks(self.dev, mem_clock, gr_clock)
            except pynvml.NVMLError_NoPermission:
                if self.nvidia_smi:
                    args = ["sudo", self.nvidia_smi, "-i", str(self.id)]
                    command_set_clocks = f"--applications-clocks={str(mem_clock)},{str(gr_clock)}"
                    subprocess.run(args + [command_set_clocks], check=True)
            self.applications_gr_clock = gr_clock
            self.applications_mem_clock = mem_clock

        # Store the fact that we have modified the clocks
        if not self.modified_clocks:
            import atexit

            atexit.register(self.reset_clocks)
        self.modified_clocks = True

    def reset_clocks(self):
        """Reset the clocks to the default clock if the device uses a non default clock."""
        if self.use_locked_clocks:
            try:
                pynvml.nvmlDeviceResetGpuLockedClocks(self.dev)
                pynvml.nvmlDeviceResetMemoryLockedClocks(self.dev)
            except pynvml.NVMLError_NoPermission:
                if self.nvidia_smi:
                    args = [
                        "sudo",
                        self.nvidia_smi,
                        "-i",
                        str(self.id),
                        "--reset-gpu-clocks",
                    ]
                    subprocess.run(args, check=True)
                    args = [
                        "sudo",
                        self.nvidia_smi,
                        "-i",
                        str(self.id),
                        "--reset-memory-clocks",
                    ]
                    subprocess.run(args, check=True)

        elif self.gr_clock_default is not None:
            gr_app_clock = pynvml.nvmlDeviceGetApplicationsClock(self.dev, pynvml.NVML_CLOCK_GRAPHICS)
            mem_app_clock = pynvml.nvmlDeviceGetApplicationsClock(self.dev, pynvml.NVML_CLOCK_MEM)
            if gr_app_clock != self.gr_clock_default or mem_app_clock != self.mem_clock_default:
                self.set_clocks(self.mem_clock_default, self.gr_clock_default)

    @property
    def gr_clock(self):
        return pynvml.nvmlDeviceGetClockInfo(self.dev, pynvml.NVML_CLOCK_GRAPHICS)

    @gr_clock.setter
    def gr_clock(self, new_clock):
        """Control the graphics clock (may require permission), only values compatible with the memory clock can be set directly."""
        if self.use_locked_clocks:
            if new_clock != self.locked_gr_clock:
                # keep the locked memory clock, the current memory clock can differ from the locked clock
                self.set_clocks(self.locked_mem_clock or self.mem_clock, new_clock)
        else:
            # if using applications clocks
            if new_clock != pynvml.nvmlDeviceGetApplicationsClock(self.dev, pynvml.NVML_CLOCK_GRAPHICS):
                self.set_clocks(self.applications_mem_clock, new_clock)

    @property
    def mem_clock(self):
        """Control the memory clock (may require permission), only values compatible with the graphics clock can be set directly."""
        return pynvml.nvmlDeviceGetClockInfo(self.dev, pynvml.NVML_CLOCK_MEM)

    @mem_clock.setter
    def mem_clock(self, new_clock):
        if self.use_locked_clocks:
            if new_clock != self.locked_mem_clock:
                # keep the locked graphics clock, the current graphics clock can differ from the locked clock
                self.set_clocks(new_clock, self.locked_gr_clock or self.gr_clock)
        # if using applications clocks
        else:
            if new_clock != pynvml.nvmlDeviceGetApplicationsClock(self.dev, pynvml.NVML_CLOCK_MEM):
                self.set_clocks(new_clock, self.applications_gr_clock)

    @property
    def temperature(self):
        """Get the GPU temperature."""
        return pynvml.nvmlDeviceGetTemperature(self.dev, pynvml.NVML_TEMPERATURE_GPU)

    @property
    def auto_boost(self):
        """Control the auto boost setting (may require permission), 0 for disable, 1 for enabled."""
        return self._auto_boost

    @auto_boost.setter
    def auto_boost(self, setting):
        # might need to use pynvml.NVML_FEATURE_DISABLED or pynvml.NVML_FEATURE_ENABLED instead of 0 or 1
        if setting not in [0, 1]:
            raise ValueError("Illegal value for auto boost enabled, should be either 0 or 1")
        pynvml.nvmlDeviceSetAutoBoostedClocksEnabled(self.dev, setting)
        self._auto_boost = pynvml.nvmlDeviceGetAutoBoostedClocksEnabled(self.dev)[0]

    def pwr_usage(self):
        """Return current power usage in milliwatts."""
        NVML_FI_DEV_POWER_INSTANT = 186
        return pynvml.nvmlDeviceGetFieldValues(self.dev, [NVML_FI_DEV_POWER_INSTANT])[0].value.uiVal

    def energy_usage(self):
        """Return total energy usage since bootup in milli joules."""
        NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION = 83
        return pynvml.nvmlDeviceGetFieldValues(self.dev, [NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION])[0].value.ullVal

    def gr_voltage(self):
        """Return current graphics voltage in millivolts."""
        args = ["nvidia-smi", "-i", str(self.id), "-q", "-d", "VOLTAGE"]
        try:
            result = subprocess.run(args, check=True, capture_output=True)
            m = re.search(r"(\d+\.\d+) mV", result.stdout.decode())
            return float(m.group(1))
        except:
            return np.nan


class NVMLContinuousObserver(ContinuousObserver):
    """Continuous observer that measures the average power from the change in the energy counter of NVML.

    NVML updates its power readings infrequently (e.g. every 500 ms on an RTX A6000), so the median of the power
    readings in a measurement window of about a second rests on only a few values. The cumulative energy counter is
    updated more often (e.g. every 100 ms). The observer records when the counter changes during the window; the energy
    between the first and the last change, divided by the time between them, is the average power. As both ends are
    taken at a change of the counter, the delay with which the counter is updated cancels out.

    If the counter changes fewer than twice in the window (e.g. the window is too short, or the device has no energy
    counter), the power is the median of the power readings instead. The same happens, with a warning, if the power
    from the counter differs more than `max_disagreement` times from the mean of the power readings: on some systems
    the counter is wrong (e.g. it increased about 15 times too slowly on an RTX A6000 with driver 595.91.07).
    """

    # minimum time in seconds between two readings of the energy counter, the counter changes much less often
    energy_read_interval = 1e-3
    # maximum factor between the power from the counter and the mean of the power readings before the counter is distrusted
    max_disagreement = 2.0
    _warned = False

    def before_start(self):
        super().before_start()
        self.energy_readings = []  # [time in s, energy counter in mJ], every time the counter changed
        self._last_energy_read = None

    def during(self):
        super().during()
        now = time.perf_counter()
        if self._last_energy_read is None or now - self._last_energy_read >= self.energy_read_interval:
            self._last_energy_read = now
            try:
                energy = self.parent.nvml.energy_usage()
            except Exception:
                return  # no energy counter, the power readings are used instead
            if not self.energy_readings or energy != self.energy_readings[-1][1]:
                self.energy_readings.append([now - self.t0, energy])

    def after_finish(self):
        super().after_finish()
        # the first reading only marks the counter value before the first observed change
        changes = self.energy_readings[1:]
        if len(changes) < 2:
            return
        (t_first, e_first), (t_last, e_last) = changes[0], changes[-1]
        counter_power = (e_last - e_first) / 1e3 / (t_last - t_first)
        readings_power = np.mean([power for _, power in self.power_readings])
        if not readings_power / self.max_disagreement <= counter_power <= readings_power * self.max_disagreement:
            if not self._warned:
                warn(
                    f"The power from NVML's energy counter ({counter_power:.1f} W) differs more than {self.max_disagreement}x "
                    f"from its power readings ({readings_power:.1f} W), using the power readings instead"
                )
                self._warned = True
            return
        self.power = counter_power
        self.energy = self.power * self.results["time"] / 1e3


class NVMLObserver(BenchmarkObserver):
    """Observer that uses NVML to monitor power, energy, clock frequencies, voltages and temperature.

    The NVMLObserver can also be used to tune application-specific clock frequencies or power limits
    in combination with other parameters.

    :param observables: List of quantities that should be observed during tuning, supported are: "power_readings",
        "nvml_power", "nvml_energy", "core_freq", "mem_freq", "temperature", "gr_voltage". If you want to measure the average power
        consumption of a GPU kernel executing on the GPU use "nvml_power", in Watt; "nvml_energy" is the energy of a single
        kernel execution in Joule. Both are measured while the kernel runs back-to-back for `continuous_duration` seconds,
        see also `use_energy_counter`. The "power_readings" are the individual power readings
        as reported by NVML and will return a lot of data if you are benchmarking many different kernel configurations.
    :type observables: list of strings

    :param device: Device ordinal used by Nvidia to identify your device, same as reported by nvidia-smi.
    :type device: integer

    :param save_all: If set to True, all data collected by the NVMLObserver for every iteration during benchmarking will be returned.
        If set to False, data will be aggregated over multiple iterations during benchmarking. False by default.
    :type save_all: boolean

    :param nvidia_smi_fallback: String with the location of your nvidia-smi executable to use when Python cannot execute with root privileges, default None.
    :type nvidia_smi_fallback: string

    :param use_locked_clocks: Boolean to opt in to using the locked clocks feature on Ampere or newer GPUs.
        Note, this setting is only relevant when you are tuning with application-specific clocks.
        If set to True, using locked clocks will be preferred over application clocks. If set to False, the Observer
        will set the GPU clocks using the application clocks feature.
        Default is False.
    :type use_locked_clocks: boolean

    :param continuous_duration: Duration to use for energy/power measurements in seconds, default 1 second.
    :type continuous_duration: float

    :param use_energy_counter: Measure "nvml_power" and "nvml_energy" from the change in NVML's energy counter, which is
        updated more often than its power readings, instead of from the median of the power readings. If the counter
        disagrees strongly with the power readings, as it does on some systems, the power readings are used with a warning.
        See :class:`NVMLContinuousObserver`. Default is False.
    :type use_energy_counter: boolean

    """

    def __init__(
        self,
        observables,
        device=None,
        save_all=False,
        nvidia_smi_fallback=None,
        use_locked_clocks=False,
        continuous_duration=1,
        use_energy_counter=False,
    ):
        """Create an NVMLObserver."""
        self.save_all = save_all
        self.device = device
        self.nvml_kwargs = dict()
        self.nvml_kwargs["use_locked_clocks"] = use_locked_clocks
        self.nvml_kwargs["nvidia_smi_fallback"] = nvidia_smi_fallback

        for obs in observables:
            if obs not in SUPPORTED_OBSERVABLES:
                raise ValueError(f"Observable {obs} not in supported: {SUPPORTED_OBSERVABLES}")
        self.observables = observables

        self.measure_power = False
        self.needs_power = ["power_readings", "nvml_power", "nvml_energy"]
        if any([obs in self.needs_power for obs in observables]):
            self.measure_power = True
            power_observables = [obs for obs in observables if obs in self.needs_power]
            continuous_observer = NVMLContinuousObserver if use_energy_counter else ContinuousObserver
            self.continuous_observer = continuous_observer(
                "nvml", power_observables, self, continuous_duration=continuous_duration
            )

        # remove power observables
        self.observables = [obs for obs in observables if obs not in self.needs_power]

        self.record_gr_voltage = False
        self.t0 = 0
        self.initial_energy_reading = None

        if "gr_voltage" in observables:
            self.record_gr_voltage = True
            self.gr_voltage_readings = []

        self.results = {}
        for obs in self.observables:
            self.results[obs + "s"] = []

        self.during_obs = [obs for obs in observables if obs in ["core_freq", "mem_freq", "temperature"]]
        self.iteration = {obs: [] for obs in self.during_obs}

    def register_device(self, dev):
        env = getattr(dev, "env", dict())
        uuid = env.get("uuid")
        pci_bus = env.get("pci_bus_id")

        if self.device is not None:
            self.nvml = nvml(device_id=self.device, **self.nvml_kwargs)
        elif uuid is not None and pci_bus is not None:
            self.nvml = nvml(device_uuid=uuid, device_pci_bus=pci_bus, **self.nvml_kwargs)
        elif uuid is not None:
            self.nvml = nvml(device_uuid=uuid, **self.nvml_kwargs)
        elif pci_bus is not None:
            self.nvml = nvml(device_pci_bus=pci_bus, **self.nvml_kwargs)
        else:
            raise ValueError(f"failed to detect NVIDIA device: no UUID or PCI-bus-id in environment: {env}")

    def read_power(self):
        """Return power in Watt"""
        return self.nvml.pwr_usage() / 1e3

    def read_energy(self):
        """Return cumulative energy usage in Joule"""
        now = self.nvml.energy_usage()

        if self.initial_energy_reading is None:
            self.initial_energy_reading = now

        return (now - self.initial_energy_reading) / 1e3

    def before_start(self):
        # clear results of the observables for next measurement
        self.iteration = {obs: [] for obs in self.during_obs}
        if self.record_gr_voltage:
            self.gr_voltage_readings = []

    def after_start(self):
        self.t0 = time.perf_counter()
        # ensure during is called at least once
        self.during()

    def during(self):
        if "temperature" in self.observables:
            self.iteration["temperature"].append(self.nvml.temperature)
        if "core_freq" in self.observables:
            self.iteration["core_freq"].append(self.nvml.gr_clock)
        if "mem_freq" in self.observables:
            self.iteration["mem_freq"].append(self.nvml.mem_clock)
        if self.record_gr_voltage:
            self.gr_voltage_readings.append([time.perf_counter() - self.t0, self.nvml.gr_voltage()])

    def after_finish(self):
        if "temperature" in self.observables:
            self.results["temperatures"].append(np.average(self.iteration["temperature"]))
        if "core_freq" in self.observables:
            self.results["core_freqs"].append(np.average(self.iteration["core_freq"]))
        if "mem_freq" in self.observables:
            self.results["mem_freqs"].append(np.average(self.iteration["mem_freq"]))

        if "gr_voltage" in self.observables:
            # readings are [time in s, graphics voltage in millivolts]
            self.results["gr_voltages"].append(np.average([voltage for _, voltage in self.gr_voltage_readings]))

    def get_results(self):
        averaged_results = {}

        # return averaged results, except when save_all is True
        for obs in self.observables:
            # save all information, if the user requested
            if self.save_all:
                averaged_results[obs + "s"] = self.results[obs + "s"]
            # save averaged results, default
            averaged_results[obs] = np.average(self.results[obs + "s"])

        # clear results for next round
        for obs in self.observables:
            self.results[obs + "s"] = []

        return averaged_results


# High-level Helper functions


def get_nvml_pwr_limits(device, n=None, quiet=False):
    """Get tunable parameter for NVML power limits, n is desired number of values."""
    d = nvml(device)
    power_limits = d.pwr_constraints
    power_limit_min = power_limits[0]
    power_limit_max = power_limits[-1]
    # Min and Max converted to Watt
    power_limit_min *= 1e-3
    power_limit_max *= 1e-3
    power_limit_round = 5
    tune_params = dict()
    if n is None:
        n = int((power_limit_max - power_limit_min) / power_limit_round) + 1

    # Rounded power limit values
    power_limits = power_limit_round * np.round((np.linspace(power_limit_min, power_limit_max, n) / power_limit_round))
    power_limits = sorted(list(set([int(power_limit) for power_limit in power_limits])))
    tune_params["nvml_pwr_limit"] = power_limits

    if not quiet:
        print("Using power limits:", tune_params["nvml_pwr_limit"])
    return tune_params


def get_nvml_gr_clocks(device, n=None, quiet=False):
    """Get tunable parameter for NVML graphics clock, n is desired number of values."""
    d = nvml(device)
    mem_clock = max(d.supported_mem_clocks)
    gr_clocks = d.supported_gr_clocks[mem_clock]

    if n and (len(gr_clocks) > n):
        indices = np.array(np.ceil(np.linspace(0, len(gr_clocks) - 1, n)), dtype=int)
        gr_clocks = np.array(gr_clocks)[indices]

    tune_params = dict()
    tune_params["nvml_gr_clock"] = list(gr_clocks)

    if not quiet:
        print("Using gr frequencies:", tune_params["nvml_gr_clock"])
    return tune_params


def get_nvml_mem_clocks(device, n=None, quiet=False):
    """Get tunable parameter for NVML memory clock, n is desired number of values."""
    d = nvml(device)
    mem_clocks = d.supported_mem_clocks

    if n and len(mem_clocks) > n:
        mem_clocks = mem_clocks[:: int(len(mem_clocks) / n)]

    tune_params = dict()
    tune_params["nvml_mem_clock"] = mem_clocks

    if not quiet:
        print("Using mem frequencies:", tune_params["nvml_mem_clock"])
    return tune_params


def get_idle_power(device, n=5, sleep_s=0.1):
    """Use NVML to measure device idle power consumption."""
    d = nvml(device)
    readings = []
    for _ in range(n):
        time.sleep(sleep_s)
        readings.append(d.pwr_usage())
    return np.mean(readings) * 1e-3  # Watt
