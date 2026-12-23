"""Tests for the selection of the sensor in the PMT observer. They do not need PMT."""

from unittest.mock import MagicMock

import pytest

from kernel_tuner.observers import pmt as kt_pmt


@pytest.fixture(autouse=True)
def fake_pmt(monkeypatch):
    monkeypatch.setattr(kt_pmt, "pmt", MagicMock())


@pytest.mark.parametrize("observable", ["amdsmi", "rocm", ["amdsmi"], [("amdsmi", "0")], {"amdsmi": "0"}])
def test_supported_sensor(observable):
    observer = kt_pmt.PMTObserver(observable)
    assert "amdsmi" in observer.observable or "rocm" in observer.observable


def test_amdsmi_device_is_kept():
    assert kt_pmt.PMTObserver({"amdsmi": "1"}).observable == {"amdsmi": "1"}


def test_unknown_sensor():
    with pytest.raises(ValueError, match="not in supported"):
        kt_pmt.PMTObserver("nonexistent")


def test_without_pmt(monkeypatch):
    monkeypatch.setattr(kt_pmt, "pmt", None)
    with pytest.raises(ImportError):
        kt_pmt.PMTObserver("amdsmi")
