"""Motor único de inferência pré-voo com paridade treino-serviço.

Centraliza a resolução de features móveis de 30 dias (estritamente passadas),
congestionamento horário por `(icao_origem, hora_partida)`, calendário brasileiro
(em cache) e execução dos modelos calibrado (LightGBM) e OLS (HC3), eliminando
duplicação de lógica no frontend e protegendo contra valores NaN.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.features.build_features import (
    FEATURE_STORE_DIR,
    MAIN_HUBS,
    MIN_ROUTE_REALIZED_FLIGHTS,
    PRIOR_DELAY_MIN,
    PRIOR_RISK_RATE,
)


def load_safe_lgbm_bundle(models_dir: Path = MODELS_DIR) -> dict:
    """Carrega o modelo nativo LightGBM e o calibrador JSON com verificação SHA-256 (sem pickle)."""
    meta_path = models_dir / "lgbm_calibrator.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_path = models_dir / str(meta["model_file"])
    actual_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    expected_sha256 = str(meta["model_sha256"])
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Falha na verificação SHA-256 de {model_path.name}: "
            f"esperado {expected_sha256[:12]}..., obtido {actual_sha256[:12]}..."
        )
    booster = lgb.Booster(model_file=str(model_path))
    return {
        "booster": booster,
        "calibrator_name": meta["calibrator_name"],
        "calibrator_meta": meta,
        "numeric_cols": meta["numeric_cols"],
        "cat_cols": meta["cat_cols"],
        "cat_categories": meta["cat_categories"],
    }


@dataclass(frozen=True)
class OnlineFeatureStore:
    """Tabelas compactas de features 30d e congestionamento horário."""

    empresa_30d: pd.DataFrame
    origem_30d: pd.DataFrame
    rota_30d: pd.DataFrame
    origem_hora: pd.DataFrame
    max_date: date


@dataclass(frozen=True)
class FlightPrediction:
    """Resultado estruturado da inferência de um único voo."""

    prob_calibrada: float
    atraso_esperado_min: float | None
    duracao_prevista_min: float
    voos_origem_hora: float
    taxa_risco_empresa_30d: float
    taxa_risco_origem_30d: float
    taxa_risco_rota_30d: float
    used_route_fallback: bool
    route_fallback_reason: str | None
    feature_date_ref: date
    is_latest_snapshot: bool


@lru_cache(maxsize=16)
def get_br_holidays(year: int) -> frozenset[date]:
    """Retorna o conjunto de feriados nacionais brasileiros para o ano (em cache)."""
    return frozenset(holidays.Brazil(years=[year]).keys())


def classify_faixa_horaria(hora_partida: int) -> str:
    """Classifica a hora de partida na faixa horária padrão do pipeline."""
    if hora_partida <= 5:
        return "madrugada"
    if hora_partida <= 11:
        return "manha"
    if hora_partida <= 17:
        return "tarde"
    return "noite"


def load_online_feature_store(store_dir: Path = FEATURE_STORE_DIR) -> OnlineFeatureStore:
    """Carrega as tabelas do Online Feature Store a partir de `data/gold/feature_store`."""
    emp = pd.read_parquet(store_dir / "empresa_30d.parquet")
    orig = pd.read_parquet(store_dir / "origem_30d.parquet")
    rota = pd.read_parquet(store_dir / "rota_30d.parquet")
    orig_hora = pd.read_parquet(store_dir / "origem_hora.parquet")

    for df_part in (emp, orig, rota):
        df_part["data_partida"] = pd.to_datetime(df_part["data_partida"]).dt.normalize()

    max_ts = pd.Timestamp(orig["data_partida"].max())
    return OnlineFeatureStore(
        empresa_30d=emp,
        origem_30d=orig,
        rota_30d=rota,
        origem_hora=orig_hora,
        max_date=max_ts.date(),
    )


def _lookup_asof(df: pd.DataFrame, key_col: str, key_val: str, target_ts: pd.Timestamp) -> pd.Series | None:
    """Busca o registro mais recente com `data_partida <= target_ts` (sem leakage futuro)."""
    sub = df.loc[df[key_col] == key_val]
    if sub.empty:
        return None
    past = sub.loc[sub["data_partida"] <= target_ts]
    if not past.empty:
        return past.iloc[-1]
    # Se a data solicitada for anterior ao primeiro registro da entidade, usa o registro mais antigo
    return sub.iloc[0]


def _safe_float(value: object, fallback: float) -> float:
    try:
        val = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return val if math.isfinite(val) else fallback


def resolve_flight_features(
    store: OnlineFeatureStore,
    icao_empresa: str,
    icao_origem: str,
    icao_destino: str,
    flight_date: date,
    hora_partida: int,
) -> dict[str, object]:
    """Resolve as features 30d estritamente passadas e congestionamento horário para o voo."""
    target_ts = pd.Timestamp(flight_date)
    is_latest = flight_date > store.max_date
    ref_date = store.max_date if is_latest else flight_date

    # 1. Companhia aérea (janela 30d estritamente passada)
    emp_row = _lookup_asof(store.empresa_30d, "icao_empresa", icao_empresa, target_ts)
    if emp_row is not None:
        taxa_emp = _safe_float(emp_row["taxa_risco_empresa_30d"], PRIOR_RISK_RATE)
        atraso_emp = _safe_float(emp_row["atraso_medio_empresa_30d"], PRIOR_DELAY_MIN)
    else:
        taxa_emp = PRIOR_RISK_RATE
        atraso_emp = PRIOR_DELAY_MIN

    # 2. Aeroporto de origem (janela 30d estritamente passada)
    orig_row = _lookup_asof(store.origem_30d, "icao_origem", icao_origem, target_ts)
    if orig_row is not None:
        taxa_orig = _safe_float(orig_row["taxa_risco_origem_30d"], PRIOR_RISK_RATE)
        atraso_orig = _safe_float(orig_row["atraso_medio_origem_30d"], PRIOR_DELAY_MIN)
        vol_orig_30d = _safe_float(orig_row["vol_voos_origem_30d"], 0.0)
    else:
        taxa_orig = PRIOR_RISK_RATE
        atraso_orig = PRIOR_DELAY_MIN
        vol_orig_30d = 0.0

    # 3. Rota (somente rotas com >= MIN_ROUTE_REALIZED_FLIGHTS voos realizados; fallback explícito)
    rota_key = f"{icao_origem}->{icao_destino}"
    rota_row = _lookup_asof(store.rota_30d, "rota", rota_key, target_ts)
    used_route_fallback = False
    route_fallback_reason: str | None = None

    if rota_row is not None:
        taxa_rota = _safe_float(rota_row["taxa_risco_rota_30d"], taxa_orig)
        atraso_rota = _safe_float(rota_row["atraso_medio_rota_30d"], atraso_orig)
        duracao_est = _safe_float(rota_row["duracao_media_min"], 105.0)
    else:
        taxa_rota = taxa_orig
        atraso_rota = atraso_orig
        duracao_est = 105.0
        used_route_fallback = True
        route_fallback_reason = (
            f"Rota {rota_key} possui menos de {MIN_ROUTE_REALIZED_FLIGHTS} voos realizados em 2025; "
            f"aplicado fallback para o perfil 30d do aeroporto de origem ({icao_origem}) e duração padrão (105 min)."
        )

    # 4. Congestionamento programado condicionado a (icao_origem, hora_partida)
    oh_match = store.origem_hora.loc[
        (store.origem_hora["icao_origem"] == icao_origem)
        & (store.origem_hora["hora_partida"] == int(hora_partida))
    ]
    if not oh_match.empty:
        voos_origem_hora = _safe_float(oh_match["voos_origem_hora"].iloc[0], 1.0)
    else:
        orig_all_hours = store.origem_hora.loc[store.origem_hora["icao_origem"] == icao_origem]
        voos_origem_hora = (
            _safe_float(orig_all_hours["voos_origem_hora"].mean(), 1.0)
            if not orig_all_hours.empty
            else 1.0
        )

    return {
        "taxa_risco_empresa_30d": taxa_emp,
        "atraso_medio_empresa_30d": atraso_emp,
        "taxa_risco_origem_30d": taxa_orig,
        "atraso_medio_origem_30d": atraso_orig,
        "vol_voos_origem_30d": vol_orig_30d,
        "taxa_risco_rota_30d": taxa_rota,
        "atraso_medio_rota_30d": atraso_rota,
        "duracao_prevista_min": duracao_est,
        "voos_origem_hora": voos_origem_hora,
        "used_route_fallback": used_route_fallback,
        "route_fallback_reason": route_fallback_reason,
        "feature_date_ref": ref_date,
        "is_latest_snapshot": is_latest,
    }


def predict_single_flight(
    lgbm_bundle: dict,
    ols_params: dict,
    store: OnlineFeatureStore,
    icao_empresa: str,
    icao_origem: str,
    icao_destino: str,
    flight_date: date,
    hora_partida: int,
    numero_assentos: float,
    duracao_prevista_min: float | None = None,
) -> FlightPrediction:
    """Executa a inferência calibrada (LightGBM) e esperada (OLS HC3) para um voo simulado."""
    if icao_origem == icao_destino:
        raise ValueError("Aeroporto de origem e destino devem ser diferentes.")
    if not (0 <= int(hora_partida) <= 23):
        raise ValueError("hora_partida deve estar entre 0 e 23.")
    if float(numero_assentos) <= 0:
        raise ValueError("numero_assentos deve ser positivo.")

    resolved = resolve_flight_features(
        store=store,
        icao_empresa=icao_empresa,
        icao_origem=icao_origem,
        icao_destino=icao_destino,
        flight_date=flight_date,
        hora_partida=int(hora_partida),
    )

    duracao = (
        float(duracao_prevista_min)
        if duracao_prevista_min is not None and float(duracao_prevista_min) > 0
        else float(resolved["duracao_prevista_min"])
    )

    mes = flight_date.month
    dia_semana = flight_date.weekday()
    fim_de_semana = int(dia_semana >= 5)
    alta_temporada = int(mes in (1, 7, 12))
    hub_origem = int(icao_origem in MAIN_HUBS)
    hub_destino = int(icao_destino in MAIN_HUBS)

    br_hols = get_br_holidays(flight_date.year)
    feriado = int(flight_date in br_hols)
    vespera_feriado = int(
        (not feriado)
        and (
            (flight_date - timedelta(days=1)) in br_hols
            or (flight_date + timedelta(days=1)) in br_hols
        )
    )
    faixa = classify_faixa_horaria(int(hora_partida))

    row_dict = {
        "hora_partida": float(hora_partida),
        "dia_semana": float(dia_semana),
        "mes": float(mes),
        "fim_de_semana": float(fim_de_semana),
        "alta_temporada": float(alta_temporada),
        "feriado": float(feriado),
        "vespera_feriado": float(vespera_feriado),
        "duracao_prevista_min": float(duracao),
        "numero_assentos": float(numero_assentos),
        "hub_origem": float(hub_origem),
        "hub_destino": float(hub_destino),
        "voos_origem_hora": float(resolved["voos_origem_hora"]),
        "taxa_risco_empresa_30d": float(resolved["taxa_risco_empresa_30d"]),
        "atraso_medio_empresa_30d": float(resolved["atraso_medio_empresa_30d"]),
        "taxa_risco_origem_30d": float(resolved["taxa_risco_origem_30d"]),
        "atraso_medio_origem_30d": float(resolved["atraso_medio_origem_30d"]),
        "taxa_risco_rota_30d": float(resolved["taxa_risco_rota_30d"]),
        "atraso_medio_rota_30d": float(resolved["atraso_medio_rota_30d"]),
        "vol_voos_origem_30d": float(resolved["vol_voos_origem_30d"]),
        "icao_empresa": icao_empresa,
        "icao_origem": icao_origem,
        "icao_destino": icao_destino,
        "faixa_horaria": faixa,
    }

    feature_cols = list(lgbm_bundle["numeric_cols"]) + list(lgbm_bundle["cat_cols"])
    X_lgb = pd.DataFrame([{k: row_dict[k] for k in feature_cols}])
    for col in lgbm_bundle["cat_cols"]:
        X_lgb[col] = pd.Categorical(X_lgb[col], categories=lgbm_bundle["cat_categories"][col])

    p_raw = float(lgbm_bundle["booster"].predict(X_lgb)[0])
    cal_meta = lgbm_bundle["calibrator_meta"]
    if lgbm_bundle["calibrator_name"] == "isotonic":
        p_cal = float(np.interp(p_raw, cal_meta["x_thresholds"], cal_meta["y_thresholds"]))
    else:
        eps = 1e-6
        p_clip = float(np.clip(p_raw, eps, 1.0 - eps))
        logit = math.log(p_clip / (1.0 - p_clip))
        z = float(cal_meta["coef"]) * logit + float(cal_meta["intercept"])
        p_cal = 1.0 / (1.0 + math.exp(-z))

    ols_features = {
        "const": 1.0,
        "fim_de_semana": float(fim_de_semana),
        "alta_temporada": float(alta_temporada),
        "feriado": float(feriado),
        "vespera_feriado": float(vespera_feriado),
        "duracao_prevista_min": float(duracao),
        "numero_assentos": float(numero_assentos),
        "hub_origem": float(hub_origem),
        "hub_destino": float(hub_destino),
        "voos_origem_hora": float(resolved["voos_origem_hora"]),
        "taxa_risco_empresa_30d": float(resolved["taxa_risco_empresa_30d"]),
        "atraso_medio_empresa_30d": float(resolved["atraso_medio_empresa_30d"]),
        "taxa_risco_origem_30d": float(resolved["taxa_risco_origem_30d"]),
        "atraso_medio_origem_30d": float(resolved["atraso_medio_origem_30d"]),
        "taxa_risco_rota_30d": float(resolved["taxa_risco_rota_30d"]),
        "atraso_medio_rota_30d": float(resolved["atraso_medio_rota_30d"]),
        "faixa_madrugada": float(faixa == "madrugada"),
        "faixa_tarde": float(faixa == "tarde"),
        "faixa_noite": float(faixa == "noite"),
        "emp_TAM": float(icao_empresa == "TAM"),
        "emp_AZU": float(icao_empresa == "AZU"),
        "emp_ACN": float(icao_empresa == "ACN"),
        "emp_OUTRAS": float(icao_empresa not in ("TAM", "AZU", "GLO", "ACN")),
    }
    params = ols_params["params"]
    atraso_raw = sum(params.get(col, 0.0) * ols_features.get(col, 0.0) for col in ols_params["columns"])
    atraso_valido = float(atraso_raw) if math.isfinite(atraso_raw) else None

    return FlightPrediction(
        prob_calibrada=float(np.clip(p_cal, 0.0, 1.0)),
        atraso_esperado_min=atraso_valido,
        duracao_prevista_min=duracao,
        voos_origem_hora=float(resolved["voos_origem_hora"]),
        taxa_risco_empresa_30d=float(resolved["taxa_risco_empresa_30d"]),
        taxa_risco_origem_30d=float(resolved["taxa_risco_origem_30d"]),
        taxa_risco_rota_30d=float(resolved["taxa_risco_rota_30d"]),
        used_route_fallback=bool(resolved["used_route_fallback"]),
        route_fallback_reason=resolved["route_fallback_reason"],  # type: ignore[arg-type]
        feature_date_ref=resolved["feature_date_ref"],  # type: ignore[arg-type]
        is_latest_snapshot=bool(resolved["is_latest_snapshot"]),
    )
