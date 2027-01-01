"""Testes unitários para engenharia de features sem leakage, calibração e PSI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build_features import enrich_calendar_and_split
from src.modeling.train_models import expected_calibration_error
from src.monitoring.drift import calculate_psi, classify_psi


def test_enrich_calendar_and_split_temporal() -> None:
    df = pd.DataFrame(
        {
            "ano": [2025, 2025, 2025],
            "mes": [1, 9, 12],
            "data_partida": pd.to_datetime(["2025-01-01", "2025-09-10", "2025-12-25"]).date,
            "hora_partida": [7, 15, 21],
            "dia_semana": [2, 2, 3],
            "icao_origem": ["SBGR", "SBCT", "SBSP"],
            "icao_destino": ["SBRJ", "SBFL", "SBBR"],
        }
    )
    out = enrich_calendar_and_split(df)

    assert list(out["split"]) == ["train", "val", "test"]
    assert list(out["alta_temporada"]) == [1, 0, 1]
    assert list(out["feriado"]) == [1, 0, 1]
    assert list(out["hub_origem"]) == [1, 0, 1]
    assert list(out["faixa_horaria"]) == ["manha", "tarde", "noite"]


def test_psi_identical_and_shifted() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, size=5000)
    same = rng.normal(0.0, 1.0, size=5000)
    shifted = rng.normal(1.2, 1.0, size=5000)

    psi_same = calculate_psi(base, same)
    psi_shift = calculate_psi(base, shifted)

    assert psi_same < 0.05
    assert classify_psi(psi_same) == "Estável"
    assert psi_shift > 0.25
    assert classify_psi(psi_shift) == "Crítico (Drift Severo)"


def test_expected_calibration_error_bounds() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_perfect = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert expected_calibration_error(y_true, y_perfect) == 0.0
