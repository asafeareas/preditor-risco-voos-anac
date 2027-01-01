"""Consultas SQL analíticas diretamente no Amazon S3 usando DuckDB (custo $0).

Substitui o Amazon Athena em contas AWS Free Plan onde o Glue/Athena são
bloqueados por SCP: lê diretamente os arquivos Parquet particionados em
`s3://<bucket>/silver/` e `s3://<bucket>/gold/` via extensões `httpfs` e `aws`
do DuckDB usando as credenciais padrão do AWS CLI (`~/.aws/credentials`).

Uso:
    python -m src.query_s3
    python -m src.query_s3 --bucket preditor-voos-anac-asafe --region us-east-1
"""

from __future__ import annotations

import argparse
import logging

import duckdb
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_BUCKET = "preditor-voos-anac-asafe"
DEFAULT_REGION = "us-east-1"


def connect_duckdb_s3(region: str = DEFAULT_REGION) -> duckdb.DuckDBPyConnection:
    """Cria conexão DuckDB configurada com `httpfs` + credenciais AWS locais."""
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("INSTALL aws; LOAD aws;")
    con.execute(
        f"CREATE OR REPLACE SECRET aws_s3_cfg (TYPE S3, PROVIDER credential_chain, REGION '{region}');"
    )
    return con


def query_silver_summary_s3(
    bucket: str = DEFAULT_BUCKET,
    region: str = DEFAULT_REGION,
) -> pd.DataFrame:
    """Executa diretamente no S3 a mesma consulta analítica de `docs/athena_setup.sql`."""
    s3_glob = f"s3://{bucket}/silver/ano=*/mes=*/*.parquet"
    sql = f"""
        SELECT
            icao_empresa,
            COUNT(*) AS total_voos,
            ROUND(100.0 * AVG(CAST(alvo_atraso_30m_ou_cancelado AS DOUBLE)), 2) AS pct_risco_atraso_ou_cancel,
            ROUND(AVG(CASE WHEN NOT voo_cancelado THEN atraso_partida_min END), 2) AS atraso_medio_min
        FROM read_parquet('{s3_glob}', hive_partitioning = true)
        WHERE codigo_tipo_linha = 'N'
        GROUP BY icao_empresa
        HAVING COUNT(*) >= 1000
        ORDER BY pct_risco_atraso_ou_cancel DESC
    """
    con = connect_duckdb_s3(region=region)
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Consulta Parquet no Amazon S3 via DuckDB.")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--region", default=DEFAULT_REGION)
    args = parser.parse_args()

    logger.info("Consultando camada silver diretamente em s3://%s/silver/ via DuckDB...", args.bucket)
    df = query_silver_summary_s3(bucket=args.bucket, region=args.region)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
