"""Engenharia de atributos estritamente temporal (zero data leakage) — ANAC VRA.

Lê as partições `data/silver/ano=*/mes=*/*.parquet`, gera atributos conhecidos
estritamente ANTES da partida prevista (calendário, operação, congestionamento
previsto e histórico móvel dos últimos 30 dias estritamente anteriores) e salva
a camada `gold` em `data/gold/features_voos_2025.parquet` (com upload opcional S3).

Uso:
    python -m src.features.build_features
    python -m src.features.build_features --s3-bucket preditor-voos-anac-asafe --aws-region us-east-1
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import duckdb
import holidays
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_AWS_REGION,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    validate_parquet_glob,
)
from src.ingestion.vra_ingest import upload_to_s3
from src.query_s3 import connect_duckdb_s3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SILVER_GLOB = "data/silver/ano=*/mes=*/*.parquet"
GOLD_PATH = Path("data/gold/features_voos_2025.parquet")
FEATURE_STORE_DIR = Path("data/gold/feature_store")
MIN_ROUTE_REALIZED_FLIGHTS = 30

# Principais hubs domésticos do Brasil (códigos ICAO)
MAIN_HUBS = frozenset(
    {"SBGR", "SBSP", "SBKP", "SBBR", "SBRJ", "SBGL", "SBCF", "SBSV", "SBRF", "SBPA"}
)

# Priors globais para suavização bayesiana (Laplace / Empirical Bayes) nas janelas móveis
PRIOR_RISK_RATE = 0.09
PRIOR_DELAY_MIN = 4.5
PRIOR_WEIGHT_EMPRESA = 100.0
PRIOR_WEIGHT_ORIGEM = 50.0
PRIOR_WEIGHT_ROTA = 30.0

# Lista explícita de features permitidas (auditoria contra data leakage)
FEATURE_COLS_NUMERIC = [
    "hora_partida",
    "dia_semana",
    "mes",
    "fim_de_semana",
    "alta_temporada",
    "feriado",
    "vespera_feriado",
    "duracao_prevista_min",
    "numero_assentos",
    "hub_origem",
    "hub_destino",
    "voos_origem_hora",
    "taxa_risco_empresa_30d",
    "atraso_medio_empresa_30d",
    "taxa_risco_origem_30d",
    "atraso_medio_origem_30d",
    "taxa_risco_rota_30d",
    "atraso_medio_rota_30d",
    "vol_voos_origem_30d",
]

FEATURE_COLS_CATEGORICAL = [
    "icao_empresa",
    "icao_origem",
    "icao_destino",
    "faixa_horaria",
]


def _extract_base_and_rolling_features(
    silver_glob: str,
    aws_region: str = DEFAULT_AWS_REGION,
) -> pd.DataFrame:
    """Usa DuckDB para extrair voos domésticos e calcular agregações móveis de 30 dias
    estritamente anteriores (`INTERVAL 30 DAYS PRECEDING` até `INTERVAL 1 DAY PRECEDING`).
    Aceita caminho local ou URI `s3://...`.
    """
    clean_glob = validate_parquet_glob(silver_glob)
    con = connect_duckdb_s3(region=aws_region) if clean_glob.startswith("s3://") else duckdb.connect()
    query = f"""
    WITH all_flights AS (
        SELECT
            icao_origem,
            CAST(partida_prevista AS DATE) AS data_partida,
            EXTRACT(HOUR FROM partida_prevista)::INT AS hora_partida
        FROM read_parquet('{clean_glob}', hive_partitioning = true)
        WHERE partida_prevista IS NOT NULL
          AND icao_origem IS NOT NULL
    ),
    -- Congestionamento programado sobre TODA a malha (N + I + G + C), recuperando
    -- tráfego internacional/cargueiro na pista/pátio (ex.: +32,5% em SBGR, +28,8% em SBGL)
    cong AS (
        SELECT
            icao_origem,
            data_partida,
            hora_partida,
            COUNT(*)::DOUBLE AS voos_origem_hora
        FROM all_flights
        GROUP BY icao_origem, data_partida, hora_partida
    ),
    base AS (
        SELECT
            icao_empresa,
            icao_origem,
            icao_destino,
            icao_origem || '->' || icao_destino AS rota,
            partida_prevista,
            chegada_prevista,
            CAST(partida_prevista AS DATE) AS data_partida,
            EXTRACT(HOUR FROM partida_prevista)::INT AS hora_partida,
            EXTRACT(ISODOW FROM partida_prevista)::INT - 1 AS dia_semana,
            mes_referencia::INT AS mes,
            ano_referencia::INT AS ano,
            COALESCE(CAST(numero_assentos AS DOUBLE), 150.0) AS numero_assentos,
            CASE
                WHEN chegada_prevista IS NOT NULL THEN
                    LEAST(GREATEST(EXTRACT(EPOCH FROM (chegada_prevista - partida_prevista)) / 60.0, 15.0), 600.0)
                ELSE 90.0
            END AS duracao_prevista_min,
            CASE
                WHEN NOT voo_cancelado AND atraso_partida_min BETWEEN -120 AND 1440
                THEN atraso_partida_min
                ELSE NULL
            END AS atraso_partida_min_clean,
            voo_cancelado,
            alvo_atraso_30m_ou_cancelado::INT AS alvo_risco
        FROM read_parquet('{clean_glob}', hive_partitioning = true)
        WHERE codigo_tipo_linha = 'N'
          AND partida_prevista IS NOT NULL
          AND icao_empresa IS NOT NULL
          AND icao_origem IS NOT NULL
          AND icao_destino IS NOT NULL
    ),
    -- Agregações diárias para janelas móveis estritamente passadas (zero leakage)
    daily_emp AS (
        SELECT
            icao_empresa,
            data_partida,
            COUNT(*)::DOUBLE AS n_voos,
            SUM(alvo_risco)::DOUBLE AS sum_risco,
            COUNT(atraso_partida_min_clean)::DOUBLE AS n_real,
            COALESCE(SUM(atraso_partida_min_clean), 0.0)::DOUBLE AS sum_atraso
        FROM base
        GROUP BY icao_empresa, data_partida
    ),
    roll_emp AS (
        SELECT
            icao_empresa,
            data_partida,
            (COALESCE(SUM(sum_risco) OVER w, 0.0) + {PRIOR_WEIGHT_EMPRESA} * {PRIOR_RISK_RATE})
                / (COALESCE(SUM(n_voos) OVER w, 0.0) + {PRIOR_WEIGHT_EMPRESA}) AS taxa_risco_empresa_30d,
            (COALESCE(SUM(sum_atraso) OVER w, 0.0) + {PRIOR_WEIGHT_EMPRESA} * {PRIOR_DELAY_MIN})
                / (COALESCE(SUM(n_real) OVER w, 0.0) + {PRIOR_WEIGHT_EMPRESA}) AS atraso_medio_empresa_30d
        FROM daily_emp
        WINDOW w AS (
            PARTITION BY icao_empresa
            ORDER BY data_partida
            RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING
        )
    ),
    daily_orig AS (
        SELECT
            icao_origem,
            data_partida,
            COUNT(*)::DOUBLE AS n_voos,
            SUM(alvo_risco)::DOUBLE AS sum_risco,
            COUNT(atraso_partida_min_clean)::DOUBLE AS n_real,
            COALESCE(SUM(atraso_partida_min_clean), 0.0)::DOUBLE AS sum_atraso
        FROM base
        GROUP BY icao_origem, data_partida
    ),
    roll_orig AS (
        SELECT
            icao_origem,
            data_partida,
            COALESCE(SUM(n_voos) OVER w, 0.0) AS vol_voos_origem_30d,
            (COALESCE(SUM(sum_risco) OVER w, 0.0) + {PRIOR_WEIGHT_ORIGEM} * {PRIOR_RISK_RATE})
                / (COALESCE(SUM(n_voos) OVER w, 0.0) + {PRIOR_WEIGHT_ORIGEM}) AS taxa_risco_origem_30d,
            (COALESCE(SUM(sum_atraso) OVER w, 0.0) + {PRIOR_WEIGHT_ORIGEM} * {PRIOR_DELAY_MIN})
                / (COALESCE(SUM(n_real) OVER w, 0.0) + {PRIOR_WEIGHT_ORIGEM}) AS atraso_medio_origem_30d
        FROM daily_orig
        WINDOW w AS (
            PARTITION BY icao_origem
            ORDER BY data_partida
            RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING
        )
    ),
    daily_rota AS (
        SELECT
            rota,
            data_partida,
            COUNT(*)::DOUBLE AS n_voos,
            SUM(alvo_risco)::DOUBLE AS sum_risco,
            COUNT(atraso_partida_min_clean)::DOUBLE AS n_real,
            COALESCE(SUM(atraso_partida_min_clean), 0.0)::DOUBLE AS sum_atraso
        FROM base
        GROUP BY rota, data_partida
    ),
    roll_rota AS (
        SELECT
            rota,
            data_partida,
            (COALESCE(SUM(sum_risco) OVER w, 0.0) + {PRIOR_WEIGHT_ROTA} * {PRIOR_RISK_RATE})
                / (COALESCE(SUM(n_voos) OVER w, 0.0) + {PRIOR_WEIGHT_ROTA}) AS taxa_risco_rota_30d,
            (COALESCE(SUM(sum_atraso) OVER w, 0.0) + {PRIOR_WEIGHT_ROTA} * {PRIOR_DELAY_MIN})
                / (COALESCE(SUM(n_real) OVER w, 0.0) + {PRIOR_WEIGHT_ROTA}) AS atraso_medio_rota_30d
        FROM daily_rota
        WINDOW w AS (
            PARTITION BY rota
            ORDER BY data_partida
            RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING
        )
    )
    SELECT
        b.ano,
        b.mes,
        b.data_partida,
        b.partida_prevista,
        b.icao_empresa,
        b.icao_origem,
        b.icao_destino,
        b.rota,
        b.hora_partida,
        b.dia_semana,
        b.numero_assentos,
        b.duracao_prevista_min,
        c.voos_origem_hora,
        re.taxa_risco_empresa_30d,
        re.atraso_medio_empresa_30d,
        ro.taxa_risco_origem_30d,
        ro.atraso_medio_origem_30d,
        ro.vol_voos_origem_30d,
        rr.taxa_risco_rota_30d,
        rr.atraso_medio_rota_30d,
        b.atraso_partida_min_clean AS alvo_atraso_min,
        b.voo_cancelado,
        b.alvo_risco
    FROM base b
    LEFT JOIN cong c
        ON b.icao_origem = c.icao_origem
       AND b.data_partida = c.data_partida
       AND b.hora_partida = c.hora_partida
    LEFT JOIN roll_emp re
        ON b.icao_empresa = re.icao_empresa
       AND b.data_partida = re.data_partida
    LEFT JOIN roll_orig ro
        ON b.icao_origem = ro.icao_origem
       AND b.data_partida = ro.data_partida
    LEFT JOIN roll_rota rr
        ON b.rota = rr.rota
       AND b.data_partida = rr.data_partida
    ORDER BY b.partida_prevista
    """
    try:
        df = con.execute(query).df()
    finally:
        con.close()
    return df


def enrich_calendar_and_split(
    df: pd.DataFrame,
    train_end: date = DEFAULT_TRAIN_END,
    val_end: date = DEFAULT_VAL_END,
) -> pd.DataFrame:
    """Adiciona calendário brasileiro, flags de hub, faixa horária e split temporal por data explícita."""
    out = df.copy()

    out["faixa_horaria"] = pd.cut(
        out["hora_partida"],
        bins=[-1, 5, 11, 17, 23],
        labels=["madrugada", "manha", "tarde", "noite"],
    ).astype(str)

    out["fim_de_semana"] = (out["dia_semana"] >= 5).astype("int8")
    out["alta_temporada"] = out["mes"].isin([1, 7, 12]).astype("int8")
    out["hub_origem"] = out["icao_origem"].isin(MAIN_HUBS).astype("int8")
    out["hub_destino"] = out["icao_destino"].isin(MAIN_HUBS).astype("int8")

    datas_ts = pd.to_datetime(out["data_partida"])
    datas = datas_ts.dt.date
    years = sorted(set(datas_ts.dt.year.dropna().astype(int).tolist()))
    br_holidays = set(holidays.Brazil(years=years).keys())
    vesperas = {d - timedelta(days=1) for d in br_holidays} | {
        d + timedelta(days=1) for d in br_holidays
    }

    out["feriado"] = datas.isin(br_holidays).astype("int8")
    out["vespera_feriado"] = (datas.isin(vesperas) & (~datas.isin(br_holidays))).astype("int8")

    # Split estritamente temporal por data explícita (seguro para histórico multi-ano)
    out["split"] = np.where(
        datas <= train_end,
        "train",
        np.where(datas <= val_end, "val", "test"),
    )
    return out


def build_online_feature_store(
    df: pd.DataFrame,
    output_dir: Path = FEATURE_STORE_DIR,
    min_route_realized: int = MIN_ROUTE_REALIZED_FLIGHTS,
) -> dict[str, Path]:
    """Materializa tabelas compactas de features móveis de 30 dias (estritamente passadas)
    e perfil horário de congestionamento para inferência online com paridade treino-serviço.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    work["data_partida"] = pd.to_datetime(work["data_partida"]).dt.normalize()

    emp_30d = (
        work.groupby(["icao_empresa", "data_partida"], as_index=False)
        .agg(
            taxa_risco_empresa_30d=("taxa_risco_empresa_30d", "first"),
            atraso_medio_empresa_30d=("atraso_medio_empresa_30d", "first"),
        )
        .sort_values(["icao_empresa", "data_partida"])
    )

    orig_30d = (
        work.groupby(["icao_origem", "data_partida"], as_index=False)
        .agg(
            taxa_risco_origem_30d=("taxa_risco_origem_30d", "first"),
            atraso_medio_origem_30d=("atraso_medio_origem_30d", "first"),
            vol_voos_origem_30d=("vol_voos_origem_30d", "first"),
        )
        .sort_values(["icao_origem", "data_partida"])
    )

    # Filtra rotas com volume mínimo de voos realizados para evitar estatísticas ruidosas/NaN
    route_counts = (
        work.groupby("rota", as_index=False)
        .agg(
            voos_total=("alvo_risco", "size"),
            voos_realizados=("alvo_atraso_min", lambda s: int(s.notna().sum())),
            duracao_media_min=("duracao_prevista_min", "mean"),
        )
    )
    valid_routes = route_counts.loc[route_counts["voos_realizados"] >= min_route_realized].copy()

    rota_30d = (
        work.loc[work["rota"].isin(valid_routes["rota"])]
        .groupby(["rota", "data_partida"], as_index=False)
        .agg(
            taxa_risco_rota_30d=("taxa_risco_rota_30d", "first"),
            atraso_medio_rota_30d=("atraso_medio_rota_30d", "first"),
        )
        .merge(valid_routes[["rota", "voos_realizados", "duracao_media_min"]], on="rota", how="left")
        .sort_values(["rota", "data_partida"])
    )

    origem_hora = (
        work.groupby(["icao_origem", "hora_partida"], as_index=False)
        .agg(voos_origem_hora=("voos_origem_hora", "mean"))
        .sort_values(["icao_origem", "hora_partida"])
    )

    paths = {
        "empresa_30d": output_dir / "empresa_30d.parquet",
        "origem_30d": output_dir / "origem_30d.parquet",
        "rota_30d": output_dir / "rota_30d.parquet",
        "origem_hora": output_dir / "origem_hora.parquet",
    }
    emp_30d.to_parquet(paths["empresa_30d"], index=False, compression="snappy")
    orig_30d.to_parquet(paths["origem_30d"], index=False, compression="snappy")
    rota_30d.to_parquet(paths["rota_30d"], index=False, compression="snappy")
    origem_hora.to_parquet(paths["origem_hora"], index=False, compression="snappy")

    logger.info(
        "Online Feature Store salvo em %s (empresas=%d, origens=%d, rotas_validas=%d, origem_hora=%d)",
        output_dir,
        emp_30d["icao_empresa"].nunique(),
        orig_30d["icao_origem"].nunique(),
        rota_30d["rota"].nunique(),
        len(origem_hora),
    )
    return paths


def build_gold_dataset(
    silver_glob: str = SILVER_GLOB,
    output_path: Path = GOLD_PATH,
    s3_bucket: str | None = None,
    aws_region: str = DEFAULT_AWS_REGION,
    train_end: date = DEFAULT_TRAIN_END,
    val_end: date = DEFAULT_VAL_END,
) -> Path:
    """Executa o pipeline silver -> gold e salva Parquet pronto para modelagem."""
    logger.info("Lendo camada silver (%s) e calculando janelas móveis de 30 dias sem leakage...", silver_glob)
    df = _extract_base_and_rolling_features(silver_glob, aws_region=aws_region)
    logger.info("Enriquecendo com calendário BR, hubs e split temporal (%d voos)...", len(df))
    df = enrich_calendar_and_split(df, train_end=train_end, val_end=val_end)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression="snappy")
    build_online_feature_store(df, output_dir=output_path.parent / "feature_store")

    split_counts = df["split"].value_counts().to_dict()
    logger.info(
        "Camada gold salva em %s (%d linhas, %d colunas | splits: %s)",
        output_path,
        len(df),
        df.shape[1],
        split_counts,
    )

    if s3_bucket:
        upload_to_s3(output_path, s3_bucket, f"gold/{output_path.name}", region_name=aws_region)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Constrói camada gold com features temporais.")
    parser.add_argument("--silver-glob", default=SILVER_GLOB)
    parser.add_argument("--output", default=str(GOLD_PATH))
    parser.add_argument("--s3-bucket", default=None)
    parser.add_argument("--aws-region", default=DEFAULT_AWS_REGION)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END.isoformat())
    parser.add_argument("--val-end", default=DEFAULT_VAL_END.isoformat())
    args = parser.parse_args()

    build_gold_dataset(
        silver_glob=args.silver_glob,
        output_path=Path(args.output),
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
        train_end=date.fromisoformat(args.train_end),
        val_end=date.fromisoformat(args.val_end),
    )


if __name__ == "__main__":
    main()
