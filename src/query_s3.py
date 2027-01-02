"""Consultas SQL analíticas diretamente no Amazon S3 usando DuckDB (custo $0).

Lê diretamente os arquivos Parquet particionados em `s3://<bucket>/silver/`
via extensões `httpfs` e `aws` do DuckDB usando a cadeia padrão de credenciais AWS.

Uso:
    python -m src.query_s3 --bucket <seu-bucket> --region us-east-1
"""

from __future__ import annotations

import argparse
import logging

import duckdb
import pandas as pd

from src.config import (
    DEFAULT_AWS_REGION,
    DEFAULT_S3_BUCKET,
    validate_aws_region,
    validate_s3_bucket,
)

logger = logging.getLogger(__name__)


def _load_or_install_extension(con: duckdb.DuckDBPyConnection, ext_name: str) -> None:
    """Carrega extensão DuckDB já instalada; executa INSTALL apenas se ausente."""
    try:
        con.execute(f"LOAD {ext_name};")
    except duckdb.Error:
        con.execute(f"INSTALL {ext_name}; LOAD {ext_name};")


def connect_duckdb_s3(region: str = DEFAULT_AWS_REGION) -> duckdb.DuckDBPyConnection:
    """Cria conexão DuckDB configurada com `httpfs` + `aws` e região validada."""
    clean_region = validate_aws_region(region)
    con = duckdb.connect()
    _load_or_install_extension(con, "httpfs")
    _load_or_install_extension(con, "aws")
    con.execute(
        f"CREATE OR REPLACE SECRET aws_s3_cfg (TYPE S3, PROVIDER credential_chain, REGION '{clean_region}');"
    )
    return con


def query_silver_summary_s3(
    bucket: str = DEFAULT_S3_BUCKET,
    region: str = DEFAULT_AWS_REGION,
) -> pd.DataFrame:
    """Executa diretamente no S3 a consulta analítica oficial (alinhada ao recorte gold)."""
    clean_bucket = validate_s3_bucket(bucket)
    s3_glob = f"s3://{clean_bucket}/silver/ano=*/mes=*/*.parquet"
    sql = """
        SELECT
            icao_empresa,
            COUNT(*) AS total_voos,
            ROUND(100.0 * AVG(CAST(alvo_atraso_30m_ou_cancelado AS DOUBLE)), 2) AS pct_risco_atraso_ou_cancel,
            ROUND(AVG(CASE WHEN NOT voo_cancelado THEN atraso_partida_min END), 2) AS atraso_medio_min
        FROM read_parquet($1, hive_partitioning = true)
        WHERE codigo_tipo_linha = 'N'
          AND partida_prevista IS NOT NULL
          AND icao_empresa IS NOT NULL
          AND icao_origem IS NOT NULL
          AND icao_destino IS NOT NULL
        GROUP BY icao_empresa
        HAVING COUNT(*) >= 1000
        ORDER BY pct_risco_atraso_ou_cancel DESC
    """
    con = connect_duckdb_s3(region=region)
    try:
        return con.execute(sql, [s3_glob]).df()
    finally:
        con.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Consulta Parquet no Amazon S3 via DuckDB.")
    parser.add_argument("--bucket", default=DEFAULT_S3_BUCKET, required=not bool(DEFAULT_S3_BUCKET))
    parser.add_argument("--region", default=DEFAULT_AWS_REGION)
    args = parser.parse_args()

    logger.info("Consultando camada silver diretamente em s3://%s/silver/ via DuckDB...", args.bucket)
    df = query_silver_summary_s3(bucket=args.bucket, region=args.region)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
