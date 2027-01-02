"""Configuração centralizada via variáveis de ambiente — Aviation Intelligence / ANAC VRA."""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Diretórios padrão (independentes do CWD, sobrescrevíveis por env var)
DATA_DIR = Path(os.getenv("VRA_DATA_DIR", str(ROOT_DIR / "data")))
MODELS_DIR = Path(os.getenv("VRA_MODELS_DIR", str(ROOT_DIR / "models")))
REPORTS_DIR = Path(os.getenv("VRA_REPORTS_DIR", str(ROOT_DIR / "reports")))

# Configuração AWS unificada (sem bucket pessoal hardcoded)
DEFAULT_AWS_REGION = os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
DEFAULT_S3_BUCKET = os.getenv("VRA_S3_BUCKET", "")

# Datas de corte do split estritamente temporal (suporta múltiplos anos sem leakage)
DEFAULT_TRAIN_END = date.fromisoformat(os.getenv("VRA_TRAIN_END", "2025-08-31"))
DEFAULT_VAL_END = date.fromisoformat(os.getenv("VRA_VAL_END", "2025-10-31"))

_AWS_REGION_RE = re.compile(r"^[a-z]{2}(-[a-z]+)+-\d+$")
_S3_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")


def validate_aws_region(region: str) -> str:
    """Valida formato de região AWS para prevenir injeção em comandos SQL DuckDB."""
    clean = region.strip()
    if not _AWS_REGION_RE.match(clean):
        raise ValueError(f"Região AWS inválida: {region!r}")
    return clean


def validate_s3_bucket(bucket: str) -> str:
    """Valida nome de bucket S3 conforme regras AWS."""
    clean = bucket.strip()
    if not _S3_BUCKET_RE.match(clean):
        raise ValueError(f"Nome de bucket S3 inválido: {bucket!r}")
    return clean


def validate_parquet_glob(glob_path: str) -> str:
    """Valida caminho/glob de leitura Parquet contra caracteres de injeção SQL."""
    clean = glob_path.strip()
    if not clean or any(ch in clean for ch in ("'", ";", "\n", "\r", "--")):
        raise ValueError(f"Caminho Parquet inválido ou inseguro: {glob_path!r}")
    return clean
