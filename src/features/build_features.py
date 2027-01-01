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
from datetime import timedelta
from pathlib import Path

import duckdb
import holidays
import numpy as np
import pandas as pd

from src.ingestion.vra_ingest import upload_to_s3
from src.query_s3 import connect_duckdb_s3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SILVER_GLOB = "data/silver/ano=*/mes=*/*.parquet"
GOLD_PATH = Path("data/gold/features_voos_2025.parquet")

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


def _extract_base_and_rolling_features(silver_glob: str, aws_region: str = "us-east-1") -> pd.DataFrame:
    """Usa DuckDB para extrair voos domésticos e calcular agregações móveis de 30 dias
    estritamente anteriores (`INTERVAL 30 DAYS PRECEDING` até `INTERVAL 1 DAY PRECEDING`).
    Aceita caminho local ou URI `s3://...`.
    """
    con = connect_duckdb_s3(region=aws_region) if silver_glob.startswith("s3://") else duckdb.connect()
    query = f"""
    WITH base AS (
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
        FROM read_parquet('{silver_glob}', hive_partitioning = true)
        WHERE codigo_tipo_linha = 'N'
          AND partida_prevista IS NOT NULL
          AND icao_empresa IS NOT NULL
          AND icao_origem IS NOT NULL
          AND icao_destino IS NOT NULL
    ),
    -- Congestionamento programado (conhecido previamente pela malha aérea)
    cong AS (
        SELECT
            icao_origem,
            data_partida,
            hora_partida,
            COUNT(*)::DOUBLE AS voos_origem_hora
        FROM base
        GROUP BY icao_origem, data_partida, hora_partida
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
    df = con.execute(query).df()
    con.close()
    return df


def enrich_calendar_and_split(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona calendário brasileiro, flags de hub, faixa horária e split temporal."""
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

    years = sorted(out["ano"].dropna().unique().astype(int).tolist())
    br_holidays = set(holidays.Brazil(years=years).keys())
    vesperas = {d - timedelta(days=1) for d in br_holidays} | {
        d + timedelta(days=1) for d in br_holidays
    }

    datas = pd.to_datetime(out["data_partida"]).dt.date
    out["feriado"] = datas.isin(br_holidays).astype("int8")
    out["vespera_feriado"] = (datas.isin(vesperas) & (~datas.isin(br_holidays))).astype("int8")

    # Split estritamente temporal (Jan-Ago treino, Set-Out validação/calibração, Nov-Dez teste OOT)
    out["split"] = np.where(
        out["mes"] <= 8,
        "train",
        np.where(out["mes"] <= 10, "val", "test"),
    )
    return out


def build_gold_dataset(
    silver_glob: str = SILVER_GLOB,
    output_path: Path = GOLD_PATH,
    s3_bucket: str | None = None,
    aws_region: str = "us-east-1",
) -> Path:
    """Executa o pipeline silver -> gold e salva Parquet pronto para modelagem."""
    logger.info("Lendo camada silver (%s) e calculando janelas móveis de 30 dias sem leakage...", silver_glob)
    df = _extract_base_and_rolling_features(silver_glob, aws_region=aws_region)
    logger.info("Enriquecendo com calendário BR, hubs e split temporal (%d voos)...", len(df))
    df = enrich_calendar_and_split(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression="snappy")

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
    parser.add_argument("--aws-region", default="us-east-1")
    args = parser.parse_args()

    build_gold_dataset(
        silver_glob=args.silver_glob,
        output_path=Path(args.output),
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
    )


if __name__ == "__main__":
    main()
