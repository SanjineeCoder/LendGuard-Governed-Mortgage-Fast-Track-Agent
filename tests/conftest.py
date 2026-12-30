"""Shared fixtures: the real HMDA files, developed once per test session."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data_raw"


@pytest.fixture(scope="session")
def raw_dir():
    if not (RAW / "hmda_DE_2019.csv").exists():
        pytest.skip("HMDA files not present (see data_raw/README.md)")
    return RAW


@pytest.fixture(scope="session")
def data_stage(raw_dir):
    from lendgov.audit import AuditLog
    from lendgov.data import run_data_stage
    log = AuditLog()
    res, cleans, raws = run_data_stage(raw_dir, log)
    return res, cleans, raws, log


@pytest.fixture(scope="session")
def dev(raw_dir):
    from lendgov.evaluation import develop
    return develop(raw_dir)


@pytest.fixture(scope="session")
def stream(dev):
    from lendgov.evaluation import build_stream
    return build_stream(dev.cleans, dev.raws, limit=4)


@pytest.fixture(scope="session")
def champion(dev):
    return dev.registry.models[dev.results[dev.champion]["id"]]
