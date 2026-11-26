"""The plate-position tolerance of the mesh verification can be set per family
(plate-unigas loosens it: snapped plate faces land ~7.5 mm off on 0.08 m plate
cells when the plume cells around the plate are much finer)."""
from __future__ import annotations

import pytest

from plumetools.nozzleplume import verify


def test_default_position_tolerance_is_unchanged(monkeypatch):
    monkeypatch.delenv("NOZZLEPLUME_POSITION_TOLERANCE", raising=False)
    assert verify.position_tolerance() == 0.05


def test_position_tolerance_from_environment(monkeypatch):
    monkeypatch.setenv("NOZZLEPLUME_POSITION_TOLERANCE", "0.15")
    assert verify.position_tolerance() == pytest.approx(0.15)


@pytest.mark.parametrize("bad", ["abc", "-0.1", "0", "1.5"])
def test_unreasonable_tolerance_is_refused(monkeypatch, bad):
    monkeypatch.setenv("NOZZLEPLUME_POSITION_TOLERANCE", bad)
    with pytest.raises(ValueError, match="NOZZLEPLUME_POSITION_TOLERANCE"):
        verify.position_tolerance()
