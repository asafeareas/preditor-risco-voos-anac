"""Ingestão local (com preparo para AWS S3/Athena) dos dados públicos VRA da ANAC.

Baixa arquivos mensais do Voo Regular Ativo (VRA), salva a camada `raw` em CSV
e gera a camada `silver` em formato Parquet particionado no padrão Hive
(`ano=YYYY/mes=MM/`), pronto para migração direta ao Amazon S3 + Athena.

Exemplo de uso:
    python -m src.ingestion.vra_ingest --start 2025-01 --end 2025-12
    python -m src.ingestion.vra_ingest --start 2025-01 --end 2025-12 --s3-bucket meu-bucket-vra
"""

from __future__ import annotations

import argparse
import io
import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_BASE_DIR = Path("data")

# URLs oficiais da ANAC (SIROS principal + fallback Dados Abertos)
URL_TEMPLATES = (
    "https://siros.anac.gov.br/siros/registros/diversos/vra/{year}/VRA_{year}_{month:02d}.csv",
    "https://siros.anac.gov.br/siros/registros/diversos/vra/{year}/VRA_{year}{month:02d}.csv",
    "https://sistemas.anac.gov.br/dadosabertos/Voos%20e%20opera%C3%A7%C3%B5es%20a%C3%A9reas/Voo%20Regular%20Ativo%20%28VRA%29/{year}/VRA_{year}_{month:02d}.csv",
)

# Mapeamento de colunas normalizadas (sem acentos, minúsculas) -> schema padrão silver
COLUMN_ALIASES: dict[str, str] = {
    "sigla_icao_empresa_aerea": "icao_empresa",
    "icaoempresaaerea": "icao_empresa",
    "empresa_aerea": "empresa_aerea",
    "numero_voo": "numero_voo",
    "numerovoo": "numero_voo",
    "codigo_di": "codigo_di",
    "codigoautorizacaodi": "codigo_di",
    "codigo_tipo_linha": "codigo_tipo_linha",
    "codigotipolinha": "codigo_tipo_linha",
    "modelo_equipamento": "modelo_equipamento",
    "numero_de_assentos": "numero_assentos",
    "sigla_icao_aeroporto_origem": "icao_origem",
    "icaoaerodromoorigem": "icao_origem",
    "descricao_aeroporto_origem": "descricao_origem",
    "sigla_icao_aeroporto_destino": "icao_destino",
    "icaoaerodromodestino": "icao_destino",
    "descricao_aeroporto_destino": "descricao_destino",
    "partida_prevista": "partida_prevista",
    "partidaprevista": "partida_prevista",
    "partida_real": "partida_real",
    "partidareal": "partida_real",
    "chegada_prevista": "chegada_prevista",
    "chegadaprevista": "chegada_prevista",
    "chegada_real": "chegada_real",
    "chegadareal": "chegada_real",
    "situacao_voo": "situacao_voo",
    "situacaovoo": "situacao_voo",
    "codigo_justificativa": "codigo_justificativa",
    "codigojustificativa": "codigo_justificativa",
}

DATETIME_COLS = ("partida_prevista", "partida_real", "chegada_prevista", "chegada_real")


@dataclass(frozen=True)
class YearMonth:
    year: int
    month: int

    @classmethod
    def parse(cls, value: str) -> "YearMonth":
        year_str, month_str = value.strip().split("-")
        year, month = int(year_str), int(month_str)
        if not (1 <= month <= 12):
            raise ValueError(f"Mês inválido: {value}")
        return cls(year=year, month=month)

    def label(self) -> str:
        return f"{self.year}-{self.month:02d}"


def iter_year_months(start: YearMonth, end: YearMonth) -> Iterable[YearMonth]:
    """Gera todos os pares (ano, mês) inclusivos entre `start` e `end`."""
    cur_y, cur_m = start.year, start.month
    while (cur_y, cur_m) <= (end.year, end.month):
        yield YearMonth(cur_y, cur_m)
        if cur_m == 12:
            cur_y += 1
            cur_m = 1
        else:
            cur_m += 1


def normalize_col_name(name: str) -> str:
    """Remove acentos, espaços extras e converte o nome da coluna para snake_case."""
    cleaned = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    cleaned = cleaned.strip().lower().replace(" ", "_").replace("-", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return COLUMN_ALIASES.get(cleaned, cleaned)


def detect_header_line(raw_bytes: bytes) -> int:
    """Detecta o índice da linha de cabeçalho ignorando eventuais metadados iniciais."""
    text_sample = raw_bytes[:4096].decode("utf-8-sig", errors="replace")
    for idx, line in enumerate(text_sample.splitlines()[:10]):
        lower = line.lower()
        if "partida" in lower and ("icao" in lower or "voo" in lower):
            return idx
    return 0


def parse_vra_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Lê o CSV bruto da ANAC tratando encoding, delimitador e cabeçalho."""
    header_idx = detect_header_line(raw_bytes)
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(
                io.BytesIO(raw_bytes),
                sep=";",
                skiprows=header_idx,
                encoding=encoding,
                dtype=str,
                low_memory=False,
            )
            if df.shape[1] > 3:
                return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Não foi possível decodificar o CSV do VRA com os encodings suportados.")


def transform_to_silver(df_raw: pd.DataFrame, ym: YearMonth) -> pd.DataFrame:
    """Padroniza schema, tipos e calcula variáveis-alvo para a camada silver."""
    df = df_raw.copy()
    df.columns = [normalize_col_name(c) for c in df.columns]

    for col in DATETIME_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="mixed", dayfirst=True, errors="coerce")

    if "numero_assentos" in df.columns:
        df["numero_assentos"] = pd.to_numeric(df["numero_assentos"], errors="coerce").astype("Int64")

    for str_col in ("icao_empresa", "codigo_di", "codigo_tipo_linha", "icao_origem", "icao_destino", "situacao_voo"):
        if str_col in df.columns:
            df[str_col] = df[str_col].astype("string").str.strip().str.upper()

    # Variáveis-alvo derivadas (nunca usar como features no treino!)
    if {"partida_prevista", "partida_real"}.issubset(df.columns):
        df["atraso_partida_min"] = (
            (df["partida_real"] - df["partida_prevista"]).dt.total_seconds() / 60.0
        )
    else:
        df["atraso_partida_min"] = pd.NA

    if {"chegada_prevista", "chegada_real"}.issubset(df.columns):
        df["atraso_chegada_min"] = (
            (df["chegada_real"] - df["chegada_prevista"]).dt.total_seconds() / 60.0
        )
    else:
        df["atraso_chegada_min"] = pd.NA

    if "situacao_voo" in df.columns:
        df["voo_cancelado"] = df["situacao_voo"].str.contains("CANCEL", na=False)
    else:
        df["voo_cancelado"] = False

    df["alvo_atraso_30m_ou_cancelado"] = (
        df["voo_cancelado"] | (df["atraso_partida_min"].fillna(-9999) > 30.0)
    ).astype("int8")

    df["ano_referencia"] = ym.year
    df["mes_referencia"] = ym.month
    return df


def download_vra_month(ym: YearMonth, timeout: int = 60) -> bytes | None:
    """Tenta baixar o CSV mensal do VRA nas URLs oficiais da ANAC."""
    headers = {"User-Agent": "preditor-risco-voos-anac/0.1 (portfolio-data-science)"}
    for template in URL_TEMPLATES:
        url = template.format(year=ym.year, month=ym.month)
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code == 200 and len(resp.content) > 500:
                logger.info("Download concluído (%s): %s (%.1f KB)", ym.label(), url, len(resp.content) / 1024)
                return resp.content
            logger.debug("URL indisponível (%s -> HTTP %s): %s", ym.label(), resp.status_code, url)
        except requests.RequestException as exc:
            logger.warning("Erro ao acessar %s: %s", url, exc)
    logger.warning("Arquivo VRA não encontrado para %s em nenhuma URL oficial.", ym.label())
    return None


def upload_to_s3(local_path: Path, bucket: str, s3_key: str, region_name: str = "us-east-2") -> None:
    """Envia um arquivo local para o Amazon S3 (usado quando a conta AWS estiver ativa)."""
    import boto3  # Import tardio para permitir execução 100% local sem credenciais AWS

    s3 = boto3.client("s3", region_name=region_name)
    s3.upload_file(str(local_path), bucket, s3_key)
    logger.info("Upload S3 concluído: s3://%s/%s", bucket, s3_key)


def ingest_period(
    start: YearMonth,
    end: YearMonth,
    base_dir: Path = DEFAULT_BASE_DIR,
    s3_bucket: str | None = None,
    aws_region: str = "us-east-2",
    force: bool = False,
) -> list[Path]:
    """Executa a ingestão completa (raw CSV + silver Parquet particionado) para o período."""
    silver_paths: list[Path] = []

    for ym in iter_year_months(start, end):
        partition = f"ano={ym.year}/mes={ym.month:02d}"
        raw_path = base_dir / "raw" / partition / f"VRA_{ym.year}_{ym.month:02d}.csv"
        silver_path = base_dir / "silver" / partition / f"vra_{ym.year}_{ym.month:02d}.parquet"

        if silver_path.exists() and not force:
            logger.info("Partição %s já existe em %s — pulando (use --force para reprocessar).", ym.label(), silver_path)
            silver_paths.append(silver_path)
            continue

        if raw_path.exists() and not force:
            logger.info("Lendo CSV raw em cache local: %s", raw_path)
            raw_bytes = raw_path.read_bytes()
        else:
            raw_bytes = download_vra_month(ym)
            if raw_bytes is None:
                continue
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(raw_bytes)

        df_raw = parse_vra_csv(raw_bytes)
        df_silver = transform_to_silver(df_raw, ym)

        silver_path.parent.mkdir(parents=True, exist_ok=True)
        df_silver.to_parquet(silver_path, index=False, compression="snappy")
        logger.info("Silver Parquet salvo: %s (%d linhas)", silver_path, len(df_silver))
        silver_paths.append(silver_path)

        if s3_bucket:
            upload_to_s3(raw_path, s3_bucket, f"raw/{partition}/{raw_path.name}", region_name=aws_region)
            upload_to_s3(silver_path, s3_bucket, f"silver/{partition}/{silver_path.name}", region_name=aws_region)

    return silver_paths


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingestão local dos dados públicos ANAC (VRA) em Parquet particionado (Hive/S3)."
    )
    parser.add_argument("--start", required=True, help="Mês inicial no formato YYYY-MM (ex.: 2025-01)")
    parser.add_argument("--end", required=True, help="Mês final no formato YYYY-MM (ex.: 2025-12)")
    parser.add_argument("--base-dir", default="data", help="Diretório base local (padrão: data)")
    parser.add_argument("--s3-bucket", default=None, help="Bucket AWS S3 opcional para upload automático")
    parser.add_argument("--aws-region", default="us-east-2", help="Região AWS do bucket S3 (padrão: us-east-2)")
    parser.add_argument("--force", action="store_true", help="Rebaixa e reprocessa partições já existentes")
    return parser


def main() -> None:
    args = build_cli().parse_args()
    start = YearMonth.parse(args.start)
    end = YearMonth.parse(args.end)
    paths = ingest_period(
        start=start,
        end=end,
        base_dir=Path(args.base_dir),
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
        force=args.force,
    )
    logger.info("Ingestão finalizada. Total de partições silver geradas/verificadas: %d", len(paths))


if __name__ == "__main__":
    main()
