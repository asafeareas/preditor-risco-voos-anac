"""Análise Exploratória Estatística (EDA) e Testes de Hipótese — ANAC VRA 2025.

Lê todas as partições Silver Parquet (`data/silver/ano=*/mes=*/*.parquet`),
aplica o recorte de voos domésticos regulares (`codigo_tipo_linha == 'N'`),
executa testes estatísticos de hipótese e gera `reports/eda_estatistica_2025.md`.

Uso:
    python -m src.eda
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import holidays
import numpy as np
import pandas as pd
from scipy import stats

from src.config import validate_parquet_glob

SILVER_GLOB = "data/silver/ano=*/mes=*/*.parquet"
REPORT_PATH = Path("reports/eda_estatistica_2025.md")


def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    denom = min(r - 1, c - 1)
    if denom <= 0 or n <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * denom)))


def assign_time_band(hour: pd.Series) -> pd.Series:
    return pd.cut(
        hour,
        bins=[-1, 5, 11, 17, 23],
        labels=["Madrugada (00-05h)", "Manhã (06-11h)", "Tarde (12-17h)", "Noite (18-23h)"],
    )


def load_domestic_flights(glob_path: str = SILVER_GLOB) -> pd.DataFrame:
    clean_glob = validate_parquet_glob(glob_path)
    con = duckdb.connect()
    query = f"""
        SELECT
            icao_empresa,
            empresa_aerea,
            codigo_tipo_linha,
            icao_origem,
            icao_destino,
            partida_prevista,
            situacao_voo,
            atraso_partida_min,
            voo_cancelado,
            alvo_atraso_30m_ou_cancelado,
            ano_referencia,
            mes_referencia
        FROM read_parquet('{clean_glob}', hive_partitioning = true)
        WHERE codigo_tipo_linha = 'N'
          AND partida_prevista IS NOT NULL
    """
    try:
        df = con.execute(query).df()
    finally:
        con.close()

    df["hora_partida"] = df["partida_prevista"].dt.hour
    df["faixa_horaria"] = assign_time_band(df["hora_partida"])
    df["alta_temporada"] = df["mes_referencia"].isin([1, 7, 12])
    df["fim_de_semana"] = df["partida_prevista"].dt.day_of_week >= 5

    br_holidays = holidays.Brazil(years=sorted(df["ano_referencia"].dropna().unique().astype(int).tolist()))
    df["feriado"] = df["partida_prevista"].dt.date.isin(br_holidays)
    df["rota"] = df["icao_origem"].astype(str) + " -> " + df["icao_destino"].astype(str)
    return df


def format_p(p: float) -> str:
    return "< 1e-16" if p < 1e-16 else f"{p:.4g}"


def run_eda() -> Path:
    df = load_domestic_flights()
    n_total = len(df)
    n_cancel = int(df["voo_cancelado"].sum())
    taxa_alvo = 100.0 * df["alvo_atraso_30m_ou_cancelado"].mean()

    realizados = df.loc[~df["voo_cancelado"] & df["atraso_partida_min"].notna(), "atraso_partida_min"]
    # Remove outliers extremos de erro de registro (> 24h ou < -2h) apenas para estatísticas descritivas
    realizados_clean = realizados[(realizados >= -120) & (realizados <= 1440)]
    q = realizados_clean.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    skew_val = float(stats.skew(realizados_clean))

    # 1. Sazonalidade mensal
    mensal = (
        df.groupby(["ano_referencia", "mes_referencia"], as_index=False)
        .agg(
            voos=("alvo_atraso_30m_ou_cancelado", "size"),
            taxa_risco_pct=("alvo_atraso_30m_ou_cancelado", lambda s: 100.0 * s.mean()),
            taxa_cancel_pct=("voo_cancelado", lambda s: 100.0 * s.mean()),
            mediana_atraso=("atraso_partida_min", "median"),
        )
        .sort_values(["ano_referencia", "mes_referencia"])
    )

    # 2. Teste Qui-Quadrado: Companhias principais (>= 5.000 voos)
    emp_counts = df["icao_empresa"].value_counts()
    top_emps = emp_counts[emp_counts >= 5000].index.tolist()
    df_top_emp = df[df["icao_empresa"].isin(top_emps)]
    ct_emp = pd.crosstab(df_top_emp["icao_empresa"], df_top_emp["alvo_atraso_30m_ou_cancelado"])
    chi2_emp, p_emp, _, _ = stats.chi2_contingency(ct_emp)
    v_emp = cramers_v(chi2_emp, len(df_top_emp), *ct_emp.shape)

    emp_table = (
        df_top_emp.groupby("icao_empresa", as_index=False)
        .agg(
            voos=("alvo_atraso_30m_ou_cancelado", "size"),
            taxa_risco_pct=("alvo_atraso_30m_ou_cancelado", lambda s: 100.0 * s.mean()),
            taxa_cancel_pct=("voo_cancelado", lambda s: 100.0 * s.mean()),
            media_atraso_min=("atraso_partida_min", "mean"),
        )
        .sort_values("taxa_risco_pct", ascending=False)
    )

    # 3. Teste Qui-Quadrado + Kruskal-Wallis: Faixa Horária
    ct_hora = pd.crosstab(df["faixa_horaria"], df["alvo_atraso_30m_ou_cancelado"])
    chi2_hora, p_hora, _, _ = stats.chi2_contingency(ct_hora)
    v_hora = cramers_v(chi2_hora, len(df), *ct_hora.shape)

    grupos_hora = [
        grp["atraso_partida_min"].dropna().values
        for _, grp in df.loc[~df["voo_cancelado"]].groupby("faixa_horaria", observed=False)
    ]
    kw_stat, kw_p = stats.kruskal(*grupos_hora)

    hora_table = (
        df.groupby("faixa_horaria", observed=False, as_index=False)
        .agg(
            voos=("alvo_atraso_30m_ou_cancelado", "size"),
            taxa_risco_pct=("alvo_atraso_30m_ou_cancelado", lambda s: 100.0 * s.mean()),
            media_atraso_min=("atraso_partida_min", "mean"),
        )
    )

    # 4. Alta temporada vs Baixa temporada (Odds Ratio + IC 95%)
    ct_temp = pd.crosstab(df["alta_temporada"], df["alvo_atraso_30m_ou_cancelado"])
    chi2_temp, p_temp, _, _ = stats.chi2_contingency(ct_temp)
    # Tabela 2x2: [[baixa_0, baixa_1], [alta_0, alta_1]]
    a, b = ct_temp.loc[True, 1], ct_temp.loc[True, 0]
    c, d = ct_temp.loc[False, 1], ct_temp.loc[False, 0]
    odds_ratio_temp = (a * d) / (b * c)
    se_log_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    or_ci_low = np.exp(np.log(odds_ratio_temp) - 1.96 * se_log_or)
    or_ci_high = np.exp(np.log(odds_ratio_temp) + 1.96 * se_log_or)

    taxa_alta = 100.0 * df.loc[df["alta_temporada"], "alvo_atraso_30m_ou_cancelado"].mean()
    taxa_baixa = 100.0 * df.loc[~df["alta_temporada"], "alvo_atraso_30m_ou_cancelado"].mean()

    # 5. Top 10 aeroportos de origem (>= 5.000 voos)
    orig_table = (
        df.groupby("icao_origem", as_index=False)
        .agg(
            voos=("alvo_atraso_30m_ou_cancelado", "size"),
            taxa_risco_pct=("alvo_atraso_30m_ou_cancelado", lambda s: 100.0 * s.mean()),
            media_atraso_min=("atraso_partida_min", "mean"),
        )
        .query("voos >= 5000")
        .sort_values("taxa_risco_pct", ascending=False)
        .head(10)
    )

    # Monta relatório Markdown
    lines = [
        "# Relatório de EDA Estatística e Testes de Hipótese — ANAC VRA (2025)",
        "",
        "## 1. Visão Geral da Base Doméstica Regular (`codigo_tipo_linha = 'N'`)",
        f"- **Total de voos analisados:** {n_total:,}".replace(",", "."),
        f"- **Voos cancelados:** {n_cancel:,} ({100.0 * n_cancel / n_total:.2f}%)".replace(",", "."),
        f"- **Taxa global do alvo (`atraso > 30 min ou cancelado`):** **{taxa_alvo:.2f}%**",
        f"- **Assimetria (skewness) do atraso em minutos (voos realizados):** `{skew_val:.2f}` *(forte assimetria à direita)*",
        "",
        "### Distribuição do Atraso na Partida (minutos, voos realizados)",
        "| Quantil | P10 | P25 | Mediana (P50) | P75 | P90 | P95 | P99 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Minutos** | {q[0.10]:.1f} | {q[0.25]:.1f} | {q[0.50]:.1f} | {q[0.75]:.1f} | {q[0.90]:.1f} | {q[0.95]:.1f} | {q[0.99]:.1f} |",
        "",
        "> **Implicação estatística para a modelagem:** a forte assimetria positiva (`skewness > 0`) e cauda longa confirmam que a Regressão Linear (OLS) para duração do atraso deve utilizar **erros-padrão robustos à heterocedasticidade (HC3)** e ser comparada a uma especificação transformada (`log1p(max(0, atraso))`) / GLM.",
        "",
        "---",
        "",
        "## 2. Testes de Hipótese",
        "",
        "### 2.1 Sazonalidade: Alta Temporada (Jan, Jul, Dez) vs. Baixa Temporada",
        f"- **Alta Temporada:** {taxa_alta:.2f}% de risco | **Baixa Temporada:** {taxa_baixa:.2f}% de risco",
        f"- **Teste Qui-Quadrado:** $\\chi^2 = {chi2_temp:.2f}$, $p = {format_p(p_temp)}$",
        f"- **Odds Ratio (Alta vs. Baixa):** **{odds_ratio_temp:.3f}** (IC 95%: `[{or_ci_low:.3f}, {or_ci_high:.3f}]`)",
        "",
        "### 2.2 Diferença entre Companhias Aéreas Principais (≥ 5.000 voos)",
        f"- **Teste Qui-Quadrado:** $\\chi^2 = {chi2_emp:.2f}$, $p = {format_p(p_emp)}$, **V de Cramér** = `{v_emp:.4f}`",
        "",
        "| Companhia (ICAO) | Voos | Risco (>30m ou Cancel.) | Cancelamento | Atraso Médio (min) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in emp_table.iterrows():
        lines.append(
            f"| `{r['icao_empresa']}` | {int(r['voos']):,} | {r['taxa_risco_pct']:.2f}% | "
            f"{r['taxa_cancel_pct']:.2f}% | {r['media_atraso_min']:.2f} |".replace(",", ".")
        )

    lines += [
        "",
        "### 2.3 Efeito da Faixa Horária de Partida",
        f"- **Teste Qui-Quadrado (risco binário):** $\\chi^2 = {chi2_hora:.2f}$, $p = {format_p(p_hora)}$, **V de Cramér** = `{v_hora:.4f}`",
        f"- **Teste de Kruskal-Wallis (duração do atraso em min):** $H = {kw_stat:.2f}$, $p = {format_p(kw_p)}$",
        "",
        "| Faixa Horária | Voos | Risco (>30m ou Cancel.) | Atraso Médio (min) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for _, r in hora_table.iterrows():
        lines.append(
            f"| {r['faixa_horaria']} | {int(r['voos']):,} | {r['taxa_risco_pct']:.2f}% | {r['media_atraso_min']:.2f} |".replace(",", ".")
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Evolução Mensal (Base para Monitoramento de Drift)",
        "| Mês | Voos Domésticos | Risco (>30m ou Cancel.) | Cancelamento | Mediana Atraso (min) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in mensal.iterrows():
        lines.append(
            f"| {int(r['ano_referencia'])}-{int(r['mes_referencia']):02d} | {int(r['voos']):,} | "
            f"{r['taxa_risco_pct']:.2f}% | {r['taxa_cancel_pct']:.2f}% | {r['mediana_atraso']:.1f} |".replace(",", ".")
        )

    lines += [
        "",
        "## 4. Top 10 Aeroportos de Origem com Maior Risco (≥ 5.000 voos)",
        "| Aeroporto (ICAO) | Voos | Risco (>30m ou Cancel.) | Atraso Médio (min) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for _, r in orig_table.iterrows():
        lines.append(
            f"| `{r['icao_origem']}` | {int(r['voos']):,} | {r['taxa_risco_pct']:.2f}% | {r['media_atraso_min']:.2f} |".replace(",", ".")
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Relatório EDA salvo em: {REPORT_PATH} ({n_total} voos domésticos analisados)")
    return REPORT_PATH


if __name__ == "__main__":
    run_eda()
