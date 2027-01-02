"""Monitoramento de Estabilidade (PSI) e Degradação Mensal — ANAC VRA 2025.

Calcula:
1. Population Stability Index (PSI) mês a mês (referência: período de treino Jan–Ago)
   sobre o score probabilístico calibrado e as principais variáveis de entrada;
2. Métricas mensais de desempenho e calibração (ROC-AUC, PR-AUC, Brier Score,
   taxa real vs. probabilidade média prevista, MAE do OLS) evidenciando o impacto
   da transição entre baixa temporada e alta temporada (dezembro).

Saídas:
- `data/gold/monitoring_monthly.parquet`
- `reports/monitoring_drift_2025.md`

Uso:
    python -m src.monitoring.drift
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)

from src.config import DEFAULT_AWS_REGION
from src.ingestion.vra_ingest import upload_to_s3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PREDICTIONS_PATH = Path("data/gold/predictions_2025.parquet")
MONITORING_PARQUET = Path("data/gold/monitoring_monthly.parquet")
MONITORING_REPORT = Path("reports/monitoring_drift_2025.md")

MONITORED_FEATURES = [
    "prob_lgbm_cal",
    "taxa_risco_empresa_30d",
    "taxa_risco_origem_30d",
    "taxa_risco_rota_30d",
    "voos_origem_hora",
    "duracao_prevista_min",
]


def calculate_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Calcula o Population Stability Index (PSI) usando quantis da distribuição de referência."""
    exp_clean = expected[~np.isnan(expected)]
    act_clean = actual[~np.isnan(actual)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(exp_clean), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(len(act_clean), 1), eps, 1.0)

    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi_val)


def classify_psi(psi_val: float) -> str:
    if psi_val < 0.10:
        return "Estável"
    if psi_val < 0.25:
        return "Atenção (Drift Moderado)"
    return "Crítico (Drift Severo)"


def run_monitoring(
    predictions_path: Path = PREDICTIONS_PATH,
    s3_bucket: str | None = None,
    aws_region: str = DEFAULT_AWS_REGION,
) -> Path:
    logger.info("Carregando previsões para monitoramento: %s", predictions_path)
    df = pd.read_parquet(predictions_path)

    ref_df = df.loc[df["split"] == "train"]
    rows = []

    for (ano, mes), grp in df.groupby(["ano", "mes"], sort=True):
        split_label = str(grp["split"].iloc[0])
        y_true = grp["alvo_risco"].to_numpy(dtype=int)
        p_cal = np.clip(grp["prob_lgbm_cal"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        p_glm = np.clip(grp["prob_glm"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)

        real_mask = (~grp["voo_cancelado"]) & grp["alvo_atraso_min"].notna()
        mae_ols = float(
            mean_absolute_error(
                grp.loc[real_mask, "alvo_atraso_min"],
                grp.loc[real_mask, "pred_atraso_min_ols"],
            )
        )

        row: dict[str, object] = {
            "ano_mes": f"{int(ano)}-{int(mes):02d}",
            "ano": int(ano),
            "mes": int(mes),
            "split": split_label,
            "temporada": "Alta" if int(mes) in (1, 7, 12) else "Baixa",
            "voos": int(len(grp)),
            "taxa_real_pct": round(100.0 * float(np.mean(y_true)), 2),
            "prob_media_lgbm_cal_pct": round(100.0 * float(np.mean(p_cal)), 2),
            "gap_calibracao_pp": round(100.0 * (float(np.mean(y_true)) - float(np.mean(p_cal))), 2),
            "roc_auc_lgbm": round(float(roc_auc_score(y_true, p_cal)), 4),
            "pr_auc_lgbm": round(float(average_precision_score(y_true, p_cal)), 4),
            "brier_lgbm_cal": round(float(brier_score_loss(y_true, p_cal)), 5),
            "brier_glm": round(float(brier_score_loss(y_true, p_glm)), 5),
            "mae_ols_min": round(mae_ols, 2),
        }

        for col in MONITORED_FEATURES:
            psi_val = calculate_psi(
                ref_df[col].to_numpy(dtype=float),
                grp[col].to_numpy(dtype=float),
            )
            row[f"psi_{col}"] = round(psi_val, 4)

        row["status_psi_score"] = classify_psi(float(row["psi_prob_lgbm_cal"]))
        rows.append(row)

    mon_df = pd.DataFrame(rows)
    MONITORING_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    mon_df.to_parquet(MONITORING_PARQUET, index=False, compression="snappy")

    # Gera relatório Markdown
    lines = [
        "# Relatório de Monitoramento de Estabilidade (PSI) e Drift Mensal — 2025",
        "",
        "Referência (*baseline*): período de treino **Jan–Ago 2025** (`split = train`).",
        "Critérios de PSI: `< 0.10` **Estável** | `0.10–0.25` **Atenção (Drift Moderado)** | `>= 0.25` **Crítico (Drift Severo)**.",
        "",
        "## 1. Desempenho e Calibração Mês a Mês (Baixa vs. Alta Temporada)",
        "| Mês | Split | Temporada | Voos | Risco Real | Prob. Média Prevista | Gap (p.p.) | ROC-AUC | PR-AUC | Brier (LGBM Cal.) | MAE OLS (min) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in mon_df.iterrows():
        lines.append(
            f"| {r['ano_mes']} | `{r['split']}` | {r['temporada']} | {int(r['voos']):,} | "
            f"{r['taxa_real_pct']:.2f}% | {r['prob_media_lgbm_cal_pct']:.2f}% | "
            f"{r['gap_calibracao_pp']:+.2f} | {r['roc_auc_lgbm']:.4f} | {r['pr_auc_lgbm']:.4f} | "
            f"{r['brier_lgbm_cal']:.5f} | {r['mae_ols_min']:.2f} |".replace(",", ".")
        )

    lines += [
        "",
        "## 2. Population Stability Index (PSI) — Score e Features-Chave",
        "| Mês | Split | PSI Score | Status Score | PSI Empresa 30d | PSI Origem 30d | PSI Rota 30d | PSI Voos/Hora |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in mon_df.iterrows():
        lines.append(
            f"| {r['ano_mes']} | `{r['split']}` | {r['psi_prob_lgbm_cal']:.4f} | {r['status_psi_score']} | "
            f"{r['psi_taxa_risco_empresa_30d']:.4f} | {r['psi_taxa_risco_origem_30d']:.4f} | "
            f"{r['psi_taxa_risco_rota_30d']:.4f} | {r['psi_voos_origem_hora']:.4f} |"
        )

    peak_row = mon_df.loc[mon_df["taxa_real_pct"].idxmax()]
    lines += [
        "",
        "## 3. Diagnóstico Executivo de Drift",
        f"- No mês de pico (**{peak_row['ano_mes']}**, *{peak_row['split']}*), a taxa real de risco subiu para **{peak_row['taxa_real_pct']:.2f}%**, enquanto a probabilidade média prevista foi de **{peak_row['prob_media_lgbm_cal_pct']:.2f}%** (gap de **{peak_row['gap_calibracao_pp']:+.2f} p.p.**).",
        f"- O PSI do score em {peak_row['ano_mes']} atingiu **{peak_row['psi_prob_lgbm_cal']:.4f}** (*{peak_row['status_psi_score']}*), demonstrando a necessidade de **recalibração periódica (Platt/Isotonic)** e **retreino com janela deslizante** antes dos meses de pico (dezembro/janeiro/julho).",
    ]

    MONITORING_REPORT.parent.mkdir(parents=True, exist_ok=True)
    MONITORING_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if s3_bucket:
        upload_to_s3(
            MONITORING_PARQUET,
            s3_bucket,
            f"gold/monitoring/{MONITORING_PARQUET.name}",
            region_name=aws_region,
        )
    logger.info("Monitoramento salvo em %s e %s", MONITORING_PARQUET, MONITORING_REPORT)
    return MONITORING_REPORT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitoramento mensal de drift e PSI.")
    parser.add_argument("--predictions", default=str(PREDICTIONS_PATH))
    parser.add_argument("--s3-bucket", default=None)
    parser.add_argument("--aws-region", default=DEFAULT_AWS_REGION)
    args = parser.parse_args()
    run_monitoring(
        predictions_path=Path(args.predictions),
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
    )
