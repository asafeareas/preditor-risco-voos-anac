"""Testes de regressão para as Correções Críticas (C1–C4) e de Alta Prioridade (A1–A7)."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.design_system import fmt_pt_int, fmt_pt_num, fmt_pt_pct, fmt_pt_pp
from src.config import validate_aws_region, validate_parquet_glob, validate_s3_bucket
from src.features.build_features import enrich_calendar_and_split
from src.inference.predictor import (
    load_online_feature_store,
    load_safe_lgbm_bundle,
    predict_single_flight,
)
from src.ingestion.vra_ingest import YearMonth, transform_to_silver

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_c1_simulator_fallback_and_no_nan() -> None:
    store = load_online_feature_store(ROOT_DIR / "data/gold/feature_store")
    lgbm_bundle = load_safe_lgbm_bundle(ROOT_DIR / "models")
    ols_params = json.loads((ROOT_DIR / "models/ols_params.json").read_text(encoding="utf-8"))

    # Rota anômala SBGR->SBSP (apenas 1 voo) deve acionar fallback e retornar OLS finito (sem NaN)
    res_anom = predict_single_flight(
        lgbm_bundle=lgbm_bundle,
        ols_params=ols_params,
        store=store,
        icao_empresa="TAM",
        icao_origem="SBGR",
        icao_destino="SBSP",
        flight_date=date(2025, 12, 18),
        hora_partida=19,
        numero_assentos=174,
    )
    assert res_anom.used_route_fallback is True
    assert res_anom.route_fallback_reason is not None
    assert res_anom.atraso_esperado_min is not None
    assert math.isfinite(res_anom.atraso_esperado_min)

    # Congestionamento horário deve variar entre 02h e 08h em SBGR
    res_mad = predict_single_flight(
        lgbm_bundle=lgbm_bundle,
        ols_params=ols_params,
        store=store,
        icao_empresa="TAM",
        icao_origem="SBGR",
        icao_destino="SBRJ",
        flight_date=date(2025, 12, 18),
        hora_partida=2,
        numero_assentos=174,
    )
    res_pico = predict_single_flight(
        lgbm_bundle=lgbm_bundle,
        ols_params=ols_params,
        store=store,
        icao_empresa="TAM",
        icao_origem="SBGR",
        icao_destino="SBRJ",
        flight_date=date(2025, 12, 18),
        hora_partida=8,
        numero_assentos=174,
    )
    assert res_mad.used_route_fallback is False
    assert res_pico.voos_origem_hora > res_mad.voos_origem_hora * 5

    with pytest.raises(ValueError):
        predict_single_flight(
            lgbm_bundle=lgbm_bundle,
            ols_params=ols_params,
            store=store,
            icao_empresa="TAM",
            icao_origem="SBGR",
            icao_destino="SBGR",
            flight_date=date(2025, 12, 18),
            hora_partida=12,
            numero_assentos=174,
        )


def test_c2_fair_regression_metrics_and_duan_fix() -> None:
    metrics = json.loads((ROOT_DIR / "reports/metrics_summary.json").read_text(encoding="utf-8"))
    reg = metrics["frente_a_regressao"]
    assert "baseline_const_y" in reg
    assert "ols_hc3_clipped_pos" in reg
    assert "val_r2" in reg["ols_hc3"] and "test_r2" in reg["ols_hc3"]
    assert "val_r2_pos" in reg["log_ols_duan"] and "test_r2_pos" in reg["log_ols_duan"]
    assert reg["log_ols_duan"]["test_r2_pos"] > 0.0


def test_c3_athena_ddl_matches_physical_parquet() -> None:
    sql = (ROOT_DIR / "docs/athena_setup.sql").read_text(encoding="utf-8")
    assert "ano_referencia BIGINT" in sql
    assert "mes_referencia BIGINT" in sql
    assert "mes STRING" in sql
    assert "voos_anac_db.gold_features" in sql
    assert "voos_anac_db.gold_predictions" in sql
    assert "voos_anac_db.gold_monitoring_monthly" in sql
    assert "partida_prevista IS NOT NULL" in sql


def test_c4_and_a1_ptbr_formatters_and_streamlit_app() -> None:
    assert fmt_pt_int(789695) == "789.695"
    assert fmt_pt_num(1234.56, 2) == "1.234,56"
    assert fmt_pt_pct(9.02, 2) == "9,02%"
    assert fmt_pt_pp(-2.3, 1) == "-2,3 p.p."
    assert fmt_pt_num(float("nan"), 1) == "N/D"

    at = AppTest.from_file(str(ROOT_DIR / "app/streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    md_all = "\n".join(m.value for m in at.markdown)
    assert "SBGR → SBRJ" in md_all
    assert "9,02%" in md_all
    assert "nan min" not in md_all.lower()

    # A1 (QA-02): recorte ACN + Alta Temporada + Madrugada (100% cancelados) deve exibir N/D, nunca nan min
    at.sidebar.multiselect[0].select("ACN")
    at.sidebar.multiselect[0].set_value(["ACN"])
    at.sidebar.radio[0].set_value("Alta Temporada (Jan, Jul, Dez)")
    at.sidebar.multiselect[1].set_value(["madrugada"])
    at.run()
    assert not at.exception
    md_filtered = "\n".join(m.value for m in at.markdown)
    assert "nan min" not in md_filtered.lower()
    assert "N/D" in md_filtered


def test_a2_nullable_target_in_silver() -> None:
    raw_df = pd.DataFrame(
        {
            "Sigla ICAO Empresa Aérea": ["TAM", "TAM", "TAM"],
            "Partida Prevista": [None, "01/01/2025 10:00", "01/01/2025 12:00"],
            "Partida Real": ["01/01/2025 10:00", "01/01/2025 10:45", None],
            "Situação Voo": ["REALIZADO", "REALIZADO", "CANCELADO"],
        }
    )
    silver = transform_to_silver(raw_df, YearMonth(2025, 1))
    assert pd.isna(silver["alvo_atraso_30m_ou_cancelado"].iloc[0])
    assert int(silver["alvo_atraso_30m_ou_cancelado"].iloc[1]) == 1
    assert int(silver["alvo_atraso_30m_ou_cancelado"].iloc[2]) == 1


def test_a3_oos_calibration_and_no_mes_feature() -> None:
    metrics = json.loads((ROOT_DIR / "reports/metrics_summary.json").read_text(encoding="utf-8"))
    clf = metrics["frente_b_classificacao"]
    assert "calibration_protocol" in clf
    assert clf["lgbm_isotonic"]["val"]["ece"] > 0.0  # não é mais 0.0 in-sample artificial
    meta = json.loads((ROOT_DIR / "models/lgbm_calibrator.json").read_text(encoding="utf-8"))
    assert "mes" not in meta["numeric_cols"]


def test_a4_safe_model_sha256_and_sql_validators(tmp_path: Path) -> None:
    # Testa detecção de adulteração SHA-256
    src_meta = json.loads((ROOT_DIR / "models/lgbm_calibrator.json").read_text(encoding="utf-8"))
    (tmp_path / "lgbm_model.txt").write_text("tampered", encoding="utf-8")
    (tmp_path / "lgbm_calibrator.json").write_text(json.dumps(src_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_safe_lgbm_bundle(tmp_path)

    # Testa validadores contra SQL injection
    assert validate_aws_region("us-east-1") == "us-east-1"
    with pytest.raises(ValueError):
        validate_aws_region("us-east-1'; DROP TABLE x;--")
    with pytest.raises(ValueError):
        validate_s3_bucket("BAD_BUCKET;DROP")
    with pytest.raises(ValueError):
        validate_parquet_glob("data/silver/*.parquet'; SELECT 1;--")


def test_a5_multiyear_date_split_no_leakage() -> None:
    df = pd.DataFrame(
        {
            "ano": [2025, 2025, 2026],
            "mes": [5, 11, 2],
            "data_partida": pd.to_datetime(["2025-05-10", "2025-11-15", "2026-02-01"]).date,
            "hora_partida": [8, 14, 19],
            "dia_semana": [5, 5, 6],
            "icao_origem": ["SBGR", "SBGR", "SBGR"],
            "icao_destino": ["SBRJ", "SBRJ", "SBRJ"],
        }
    )
    out = enrich_calendar_and_split(df, train_end=date(2025, 8, 31), val_end=date(2025, 10, 31))
    # Fev/2026 NÃO pode vazar para `train` (como acontecia com `mes <= 8`)
    assert list(out["split"]) == ["train", "test", "test"]


def test_phase3_vif_under_5_and_float32_parquet_and_wcag() -> None:
    import pyarrow.parquet as pq

    from app.design_system import COLORS

    metrics = json.loads((ROOT_DIR / "reports/metrics_summary.json").read_text(encoding="utf-8"))
    # DS-05: multicolinearidade resolvida (VIF máximo < 5)
    assert metrics["frente_a_regressao"]["ols_hc3"]["max_vif"] < 5.0

    # DE-09: previsões salvas em float32 com ZSTD
    schema = pq.read_schema(ROOT_DIR / "data/gold/predictions_2025.parquet")
    for col in ("pred_atraso_min_ols", "prob_glm", "prob_lgbm_raw", "prob_lgbm_cal"):
        assert str(schema.field(col).type) == "float"

    # UX-04: text_muted elevado para WCAG 2.1 AA
    assert COLORS["text_muted"] == "#8494A7"


def test_pipeline_cli_parser() -> None:
    from src.pipeline import build_cli

    args = build_cli().parse_args(["run", "--skip-ingest", "--skip-eda"])
    assert args.command == "run"
    assert args.skip_ingest is True
    assert args.skip_eda is True


