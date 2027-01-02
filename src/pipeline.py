"""Orquestrador CLI unificado do pipeline Aviation Intelligence / ANAC VRA.

Executa ponta a ponta todas as etapas do projeto em um único comando:
    1. Ingestão ANAC VRA (raw CSV -> silver Parquet + upload S3 opcional)
    2. EDA estatística e testes de hipótese
    3. Engenharia de atributos temporal (gold + Online Feature Store 30d)
    4. Modelagem estatística (OLS/Log-OLS/GLM) + LightGBM calibrado OOS (sem pickle)
    5. Monitoramento mensal de drift e PSI

Uso:
    python -m src.pipeline run --skip-ingest
    python -m src.pipeline run --start 2025-01 --end 2025-12 --s3-bucket seu-bucket
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

from src.config import DEFAULT_AWS_REGION, DEFAULT_TRAIN_END, DEFAULT_VAL_END
from src.eda import run_eda
from src.features.build_features import GOLD_PATH, SILVER_GLOB, build_gold_dataset
from src.ingestion.vra_ingest import YearMonth, ingest_period
from src.modeling.train_models import run_training
from src.monitoring.drift import run_monitoring

logger = logging.getLogger(__name__)


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Orquestrador ponta a ponta do pipeline Aviation Intelligence (ANAC VRA)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Executa o pipeline completo.")
    run_p.add_argument("--skip-ingest", action="store_true", help="Pula download/ingestão (usa silver local)")
    run_p.add_argument("--skip-eda", action="store_true", help="Pula geração do relatório de EDA")
    run_p.add_argument("--start", default="2025-01", help="Mês inicial YYYY-MM (padrão: 2025-01)")
    run_p.add_argument("--end", default="2025-12", help="Mês final YYYY-MM (padrão: 2025-12)")
    run_p.add_argument("--s3-bucket", default=None, help="Bucket AWS S3 opcional para sincronização")
    run_p.add_argument("--aws-region", default=DEFAULT_AWS_REGION, help="Região AWS (padrão: us-east-1)")
    run_p.add_argument("--train-end", default=DEFAULT_TRAIN_END.isoformat(), help="Data final do treino")
    run_p.add_argument("--val-end", default=DEFAULT_VAL_END.isoformat(), help="Data final da validação")
    run_p.add_argument("--force", action="store_true", help="Força reprocessamento da ingestão")
    return parser


def run_pipeline(args: argparse.Namespace) -> None:
    if not args.skip_ingest:
        logger.info("[1/5] Executando ingestão ANAC VRA (%s -> %s)...", args.start, args.end)
        ingest_period(
            start=YearMonth.parse(args.start),
            end=YearMonth.parse(args.end),
            s3_bucket=args.s3_bucket,
            aws_region=args.aws_region,
            force=args.force,
        )
    else:
        logger.info("[1/5] Ingestão pulada (--skip-ingest).")

    if not args.skip_eda:
        logger.info("[2/5] Executando EDA estatística...")
        run_eda()
    else:
        logger.info("[2/5] EDA pulada (--skip-eda).")

    logger.info("[3/5] Construindo camada gold + Online Feature Store 30d...")
    gold_path = build_gold_dataset(
        silver_glob=SILVER_GLOB,
        output_path=Path(GOLD_PATH),
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
        train_end=date.fromisoformat(args.train_end),
        val_end=date.fromisoformat(args.val_end),
    )

    logger.info("[4/5] Treinando modelos estatísticos e LightGBM calibrado OOS...")
    run_training(
        gold_path=gold_path,
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
    )

    logger.info("[5/5] Calculando monitoramento de drift e PSI mensal...")
    run_monitoring(
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
    )
    logger.info("Pipeline completo finalizado com sucesso.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_cli().parse_args()
    if args.command == "run":
        run_pipeline(args)


if __name__ == "__main__":
    main()
