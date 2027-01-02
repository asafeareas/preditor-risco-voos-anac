"""Plataforma de Aviation Intelligence & Operational Analytics — ANAC VRA 2025.

Dashboard executivo desenvolvido em Streamlit + Plotly sobre a camada `gold`
(AWS S3 + DuckDB), preservando integralmente toda a lógica estatística,
modelagem calibrada e monitoramento de drift (PSI).

Uso:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Garante que a raiz do projeto esteja no sys.path quando executado via `streamlit run`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.design_system import (
    COLORS,
    FONT_MONO,
    RISK_LOW_MAX,
    RISK_MOD_MAX,
    fmt_pt_int,
    fmt_pt_num,
    fmt_pt_pct,
    fmt_pt_pp,
    inject_design_system_css,
    register_plotly_template,
    render_briefing,
    render_diagnostic_panel,
    render_kpi_strip,
    render_masthead,
    render_plotly_chart,
    render_section_header,
    risk_color,
    risk_tone,
    style_plotly_fig,
)
from src.inference.predictor import (
    OnlineFeatureStore,
    load_online_feature_store,
    load_safe_lgbm_bundle,
    predict_single_flight,
)

st.set_page_config(
    page_title="ANAC Flight Risk Intelligence — 2025",
    layout="wide",
    initial_sidebar_state="expanded",
)

AIRLINE_NAMES = {
    "TAM": "LATAM (TAM)",
    "AZU": "Azul (AZU)",
    "GLO": "GOL (GLO)",
    "ACN": "Azul Conecta (ACN)",
    "PTB": "Voepass (PTB)",
    "SID": "Sideral (SID)",
    "ABJ": "Abaeté (ABJ)",
}

AIRPORT_NAMES = {
    "SBGR": "Guarulhos (SBGR)",
    "SBSP": "Congonhas (SBSP)",
    "SBKP": "Viracopos (SBKP)",
    "SBBR": "Brasília (SBBR)",
    "SBRJ": "Santos Dumont (SBRJ)",
    "SBGL": "Galeão (SBGL)",
    "SBCF": "Confins (SBCF)",
    "SBSV": "Salvador (SBSV)",
    "SBRF": "Recife (SBRF)",
    "SBPA": "Porto Alegre (SBPA)",
    "SBCT": "Curitiba (SBCT)",
    "SBFL": "Florianópolis (SBFL)",
    "SBFZ": "Fortaleza (SBFZ)",
    "SBBE": "Belém (SBBE)",
    "SBEG": "Manaus (SBEG)",
    "SBFI": "Foz do Iguaçu (SBFI)",
    "SBUL": "Uberlândia (SBUL)",
    "SBNF": "Navegantes (SBNF)",
    "SBPS": "Porto Seguro (SBPS)",
    "SBRP": "Ribeirão Preto (SBRP)",
    "SBLO": "Londrina (SBLO)",
    "SBMG": "Maringá (SBMG)",
    "SBSR": "S. J. do Rio Preto (SBSR)",
    "SBGO": "Goiânia (SBGO)",
    "SBVT": "Vitória (SBVT)",
    "SBMO": "Maceió (SBMO)",
    "SBNT": "Natal (SBNT)",
    "SBCY": "Cuiabá (SBCY)",
}

FAIXA_LABELS = {
    "madrugada": "Madrugada (00–05h)",
    "manha": "Manhã (06–11h)",
    "tarde": "Tarde (12–17h)",
    "noite": "Noite (18–23h)",
}

MES_NOMES = {
    1: "Jan",
    2: "Fev",
    3: "Mar",
    4: "Abr",
    5: "Mai",
    6: "Jun",
    7: "Jul",
    8: "Ago",
    9: "Set",
    10: "Out",
    11: "Nov",
    12: "Dez",
}


def label_airline(code: str) -> str:
    return AIRLINE_NAMES.get(code, code)


def label_airport(code: str) -> str:
    return AIRPORT_NAMES.get(code, code)


@st.cache_data(show_spinner="Carregando dados da camada gold...")
def load_dashboard_data() -> dict[str, object]:
    preds = pd.read_parquet(ROOT_DIR / "data/gold/predictions_2025.parquet")
    monitoring = pd.read_parquet(ROOT_DIR / "data/gold/monitoring_monthly.parquet")
    metrics = json.loads((ROOT_DIR / "reports/metrics_summary.json").read_text(encoding="utf-8"))
    glm_or = pd.read_csv(ROOT_DIR / "reports/glm_odds_ratios.csv")
    ols_coef = pd.read_csv(ROOT_DIR / "reports/ols_coefficients.csv")
    feat_imp = pd.read_csv(ROOT_DIR / "reports/lgbm_feature_importance.csv")

    emp_stats = (
        preds.groupby("icao_empresa", as_index=False)
        .agg(
            taxa_risco=("alvo_risco", "mean"),
            atraso_medio=("alvo_atraso_min", "mean"),
            voos=("alvo_risco", "size"),
        )
        .sort_values("voos", ascending=False)
    )
    orig_stats = (
        preds.groupby("icao_origem", as_index=False)
        .agg(
            taxa_risco=("alvo_risco", "mean"),
            atraso_medio=("alvo_atraso_min", "mean"),
            voos_hora_medio=("voos_origem_hora", "mean"),
            voos=("alvo_risco", "size"),
        )
        .sort_values("voos", ascending=False)
    )
    feature_store = load_online_feature_store(ROOT_DIR / "data/gold/feature_store")

    return {
        "preds": preds,
        "monitoring": monitoring,
        "metrics": metrics,
        "glm_or": glm_or,
        "ols_coef": ols_coef,
        "feat_imp": feat_imp,
        "emp_stats": emp_stats,
        "orig_stats": orig_stats,
        "feature_store": feature_store,
    }


@st.cache_resource(show_spinner="Carregando modelos calibrados...")
def load_models() -> tuple[dict, dict]:
    lgbm_bundle = load_safe_lgbm_bundle(ROOT_DIR / "models")
    ols_params = json.loads((ROOT_DIR / "models/ols_params.json").read_text(encoding="utf-8"))
    return lgbm_bundle, ols_params


def main() -> None:
    inject_design_system_css()
    register_plotly_template()

    try:
        data = load_dashboard_data()
        lgbm_bundle, ols_params = load_models()
    except (FileNotFoundError, OSError, ValueError) as exc:
        st.error(
            f"Não foi possível carregar os artefatos da camada gold ou modelos: {exc}. "
            "Execute `python -m src.features.build_features`, `python -m src.modeling.train_models` "
            "e `python -m src.monitoring.drift` antes de iniciar o dashboard."
        )
        st.stop()

    preds: pd.DataFrame = data["preds"]
    monitoring: pd.DataFrame = data["monitoring"]
    metrics: dict = data["metrics"]
    glm_or: pd.DataFrame = data["glm_or"]
    ols_coef: pd.DataFrame = data["ols_coef"]
    feat_imp: pd.DataFrame = data["feat_imp"]
    emp_stats: pd.DataFrame = data["emp_stats"]
    orig_stats: pd.DataFrame = data["orig_stats"]
    feature_store: OnlineFeatureStore = data["feature_store"]

    # Benchmarks globais calculados dinamicamente da base completa
    base_total_voos = len(preds)
    base_taxa_risco = 100.0 * float(preds["alvo_risco"].mean())
    base_taxa_cancel = 100.0 * float(preds["voo_cancelado"].mean())

    # =========================================================================
    # SIDEBAR — FILTROS OPERACIONAIS AGRUPADOS
    # =========================================================================
    with st.sidebar:
        st.markdown(
            '<div class="av-sidebar-brand">AERO<span>INTEL</span> // CONTROLES</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="av-scope-badge">ESCOPO: ABA 1 (VISÃO EXECUTIVA)<br>Abas 2–4 usam base completa</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="av-sidebar-group">01 · Operadoras</div>', unsafe_allow_html=True)
        top_airlines = ["TAM", "AZU", "GLO", "ACN"]
        sel_airlines = st.multiselect(
            "Companhias Aéreas",
            options=top_airlines + ["OUTRAS"],
            default=top_airlines + ["OUTRAS"],
            format_func=lambda x: "Outras Operadoras" if x == "OUTRAS" else label_airline(x),
            label_visibility="collapsed",
        )

        st.markdown('<hr class="av-sidebar-divider">', unsafe_allow_html=True)
        st.markdown('<div class="av-sidebar-group">02 · Sazonalidade</div>', unsafe_allow_html=True)
        sel_temporada = st.radio(
            "Temporada",
            options=["Todas", "Alta Temporada (Jan, Jul, Dez)", "Baixa Temporada"],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown('<hr class="av-sidebar-divider">', unsafe_allow_html=True)
        st.markdown('<div class="av-sidebar-group">03 · Janela Horária</div>', unsafe_allow_html=True)
        sel_faixas = st.multiselect(
            "Faixa Horária",
            options=["madrugada", "manha", "tarde", "noite"],
            default=["madrugada", "manha", "tarde", "noite"],
            format_func=lambda x: FAIXA_LABELS[x],
            label_visibility="collapsed",
        )

        st.markdown('<hr class="av-sidebar-divider">', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="av-sidebar-group">Arquitetura & Telemetria</div>
            <div class="av-sidebar-meta">
                FONTE: <strong>ANAC VRA 2025</strong><br>
                BASE: <strong>{fmt_pt_int(base_total_voos)} voos domésticos</strong><br>
                DATA LAKE: <strong>AWS S3 / Parquet Gold</strong><br>
                ENGINE SQL: <strong>DuckDB + Feature Store 30d</strong><br>
                MODELOS: <strong>LGBM Isotônico · GLM · OLS HC3</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Aplica filtros exatamente com a mesma lógica científica original
    df_filt = preds.copy()
    emp_group = df_filt["icao_empresa"].where(df_filt["icao_empresa"].isin(top_airlines), "OUTRAS")
    df_filt = df_filt[emp_group.isin(sel_airlines)]
    if sel_temporada == "Alta Temporada (Jan, Jul, Dez)":
        df_filt = df_filt[df_filt["alta_temporada"] == 1]
    elif sel_temporada == "Baixa Temporada":
        df_filt = df_filt[df_filt["alta_temporada"] == 0]
    df_filt = df_filt[df_filt["faixa_horaria"].isin(sel_faixas)]

    # =========================================================================
    # MASTHEAD PRINCIPAL
    # =========================================================================
    render_masthead(
        kicker="Aviation Intelligence // ANAC VRA 2025",
        title="Monitoramento & Predição de Risco Operacional de Voos",
        subtitle=(
            "Plataforma analítica para quantificação probabilística de atrasos (>30 min) e cancelamentos "
            "na malha doméstica brasileira, com explicabilidade estatística e governança de drift."
        ),
        meta_items=[
            ("ESCOPO", "DOMÉSTICO REGULAR"),
            ("PERÍODO", "JAN–DEZ 2025"),
            ("SPLIT OOT", "NOV–DEZ"),
        ],
    )

    tab_exec, tab_sim, tab_drivers, tab_drift = st.tabs(
        [
            "Visão Executiva & Insights",
            "Simulador de Risco",
            "Drivers Estatísticos",
            "Saúde do Modelo & Drift (PSI)",
        ]
    )

    # =========================================================================
    # ABA 1: VISÃO EXECUTIVA & INSIGHTS
    # =========================================================================
    with tab_exec:
        if df_filt.empty:
            st.warning("Nenhum voo encontrado com os filtros selecionados. Ajuste os controles na barra lateral.")
        else:
            total_voos = len(df_filt)
            taxa_risco = 100.0 * float(df_filt["alvo_risco"].mean())
            taxa_cancel = 100.0 * float(df_filt["voo_cancelado"].mean())
            realizados = df_filt.loc[~df_filt["voo_cancelado"], "alvo_atraso_min"].dropna()
            atraso_med = float(realizados.mean()) if not realizados.empty else float("nan")
            atraso_med_str = f"{fmt_pt_num(atraso_med, 1)} min" if math.isfinite(atraso_med) else "N/D"

            mensal = (
                df_filt.groupby("mes", as_index=False)
                .agg(
                    voos=("alvo_risco", "size"),
                    risco_pct=("alvo_risco", lambda s: 100.0 * float(s.mean())),
                    cancel_pct=("voo_cancelado", lambda s: 100.0 * float(s.mean())),
                )
                .sort_values("mes")
            )
            mensal["mes_nome"] = mensal["mes"].map(MES_NOMES)
            pico_row = mensal.loc[mensal["risco_pct"].idxmax()]
            pico_mes_nome = str(pico_row["mes_nome"])
            pico_risco = float(pico_row["risco_pct"])

            render_kpi_strip(
                [
                    {
                        "label": "Voos Domésticos Analisados",
                        "value": fmt_pt_int(total_voos),
                        "sub": f"Atraso médio realizados: {atraso_med_str}",
                    },
                    {
                        "label": "Risco (>30m ou Cancel.)",
                        "value": fmt_pt_pct(taxa_risco, 2),
                        "sub": f"{fmt_pt_pp(taxa_risco - base_taxa_risco, 2)} vs média anual ({fmt_pt_pct(base_taxa_risco, 2)})",
                        "value_tone": risk_tone(taxa_risco),
                        "sub_tone": "risk" if taxa_risco > base_taxa_risco else "ok",
                    },
                    {
                        "label": "Taxa de Cancelamento",
                        "value": fmt_pt_pct(taxa_cancel, 2),
                        "sub": f"Média nacional 2025: {fmt_pt_pct(base_taxa_cancel, 2)}",
                    },
                    {
                        "label": f"Pico no Recorte ({pico_mes_nome})",
                        "value": fmt_pt_pct(pico_risco, 2),
                        "sub": f"{fmt_pt_pp(pico_risco - base_taxa_risco, 2)} vs média anual",
                        "value_tone": risk_tone(pico_risco),
                        "sub_tone": "risk" if pico_risco > base_taxa_risco else "ok",
                    },
                ]
            )

            faixa_df = (
                df_filt.groupby("faixa_horaria", as_index=False)
                .agg(
                    voos=("alvo_risco", "size"),
                    risco_pct=("alvo_risco", lambda s: 100.0 * float(s.mean())),
                )
            )
            ordem = ["madrugada", "manha", "tarde", "noite"]
            faixa_df["faixa_horaria"] = pd.Categorical(faixa_df["faixa_horaria"], categories=ordem, ordered=True)
            faixa_df = faixa_df.sort_values("faixa_horaria")
            faixa_df["label"] = faixa_df["faixa_horaria"].astype(str).map(FAIXA_LABELS)

            pior_faixa = faixa_df.loc[faixa_df["risco_pct"].idxmax()]
            melhor_faixa = faixa_df.loc[faixa_df["risco_pct"].idxmin()]
            emp_resumo = (
                df_filt.groupby("icao_empresa", as_index=False)
                .agg(voos=("alvo_risco", "size"), risco_pct=("alvo_risco", lambda s: 100.0 * float(s.mean())))
            )
            emp_relev = emp_resumo.loc[emp_resumo["voos"] >= 1000]
            if emp_relev.empty:
                emp_relev = emp_resumo
            melhor_emp = emp_relev.loc[emp_relev["risco_pct"].idxmin()]
            pior_emp = emp_relev.loc[emp_relev["risco_pct"].idxmax()]

            is_full_scope = total_voos == base_total_voos
            briefing_scope = "Base Completa 2025" if is_full_scope else f"Recorte Filtrado ({fmt_pt_int(total_voos)} voos)"

            render_briefing(
                header=f"Executive Intelligence Briefing // {briefing_scope}",
                items=[
                    (
                        "Efeito Cascata Diário",
                        (f'Maior risco em <span class="av-num">{html.escape(str(pior_faixa["label"]))}</span> '
                        f'(<span class="av-num-risk">{fmt_pt_pct(float(pior_faixa["risco_pct"]), 2)}</span>) vs. menor risco em '
                        f'<span class="av-num">{html.escape(str(melhor_faixa["label"]))}</span> '
                        f'(<span class="av-num-ok">{fmt_pt_pct(float(melhor_faixa["risco_pct"]), 2)}</span>).'),
                    ),
                    (
                        "Sazonalidade no Recorte",
                        (f'O mês de pico neste recorte é <span class="av-num">{html.escape(pico_mes_nome)}/2025</span> '
                        f'com <span class="av-num-risk">{fmt_pt_pct(pico_risco, 2)}</span> de risco '
                        f'(<span class="av-num">{fmt_pt_pp(pico_risco - base_taxa_risco, 2)}</span> vs. média nacional de '
                        f'<span class="av-num">{fmt_pt_pct(base_taxa_risco, 2)}</span>).'),
                    ),
                    (
                        "Dispersão entre Operadoras",
                        (f'Menor risco em <span class="av-num">{html.escape(label_airline(str(melhor_emp["icao_empresa"])))}</span> '
                        f'(<span class="av-num-ok">{fmt_pt_pct(float(melhor_emp["risco_pct"]), 2)}</span>) frente a '
                        f'<span class="av-num">{html.escape(label_airline(str(pior_emp["icao_empresa"])))}</span> '
                        f'(<span class="av-num-risk">{fmt_pt_pct(float(pior_emp["risco_pct"]), 2)}</span>).'),
                    ),
                ],
                tone="neutral",
            )

            col_left, col_right = st.columns([1.35, 1.0], gap="large")

            with col_left:
                mensal["categoria"] = np.where(
                    mensal["mes"] == 12,
                    "Pico Crítico (Dez)",
                    np.where(mensal["mes"].isin([1, 7]), "Alta Temporada", "Baixa Temporada"),
                )

                fig_mes = px.bar(
                    mensal,
                    x="mes_nome",
                    y="risco_pct",
                    color="categoria",
                    category_orders={
                        "mes_nome": ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
                    },
                    color_discrete_map={
                        "Baixa Temporada": COLORS["neutral_bar"],
                        "Alta Temporada": COLORS["risk_mod"],
                        "Pico Crítico (Dez)": COLORS["risk_high"],
                    },
                    text=mensal["risco_pct"].map(lambda v: fmt_pt_pct(v, 1)),
                    custom_data=["voos", "cancel_pct"],
                    title="Evolução Mensal do Risco (>30m ou Cancel.)",
                    labels={"mes_nome": "", "risco_pct": "Taxa de Risco (%)", "categoria": ""},
                )
                fig_mes.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    textfont={"family": FONT_MONO, "size": 10, "color": COLORS["text_secondary"]},
                    hovertemplate=(
                        "<b>%{x}/2025</b><br>"
                        "Risco: %{y:.2f}%<br>"
                        "Cancelamento: %{customdata[1]:.2f}%<br>"
                        "Voos: %{customdata[0]:,}<extra></extra>"
                    ),
                )
                fig_mes.add_hline(
                    y=base_taxa_risco,
                    line_dash="dot",
                    line_color=COLORS["accent_primary"],
                    line_width=1.2,
                )
                fig_mes.add_annotation(
                    xref="paper",
                    x=0.01,
                    xanchor="left",
                    y=base_taxa_risco,
                    yanchor="bottom",
                    text=f"Média anual {fmt_pt_pct(base_taxa_risco, 2)}",
                    showarrow=False,
                    yshift=6,
                    font={"family": FONT_MONO, "size": 10, "color": COLORS["accent_primary"]},
                    bgcolor="rgba(9, 11, 16, 0.85)",
                    borderpad=3,
                )
                style_plotly_fig(fig_mes, height=380, show_legend=True)
                fig_mes.update_yaxes(range=[0, max(22.5, float(mensal["risco_pct"].max()) * 1.25)])
                render_plotly_chart(fig_mes)

            with col_right:
                faixa_colors = {
                    "madrugada": COLORS["neutral_bar"],
                    "manha": COLORS["neutral_bar_hi"],
                    "tarde": COLORS["risk_mod"],
                    "noite": COLORS["risk_high"],
                }

                fig_faixa = go.Figure(
                    go.Bar(
                        x=faixa_df["label"],
                        y=faixa_df["risco_pct"],
                        marker_color=[faixa_colors[str(f)] for f in faixa_df["faixa_horaria"]],
                        text=faixa_df["risco_pct"].map(lambda v: fmt_pt_pct(v, 2)),
                        textposition="outside",
                        textfont={"family": FONT_MONO, "size": 11, "color": COLORS["text_primary"]},
                        customdata=faixa_df["voos"],
                        hovertemplate=(
                            "<b>%{x}</b><br>"
                            "Risco: %{y:.2f}%<br>"
                            "Voos: %{customdata:,}<extra></extra>"
                        ),
                    )
                )
                fig_faixa.update_layout(
                    title="Efeito Cascata por Faixa Horária",
                    yaxis_title="Taxa de Risco (%)",
                )
                style_plotly_fig(fig_faixa, height=380, show_legend=False)
                fig_faixa.update_yaxes(range=[0, max(13.5, float(faixa_df["risco_pct"].max()) * 1.22)])
                render_plotly_chart(fig_faixa)

            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                emp_viz = (
                    df_filt.groupby("icao_empresa", as_index=False)
                    .agg(
                        voos=("alvo_risco", "size"),
                        risco_pct=("alvo_risco", lambda s: 100.0 * float(s.mean())),
                        cancel_pct=("voo_cancelado", lambda s: 100.0 * float(s.mean())),
                    )
                    .query("voos >= 1000")
                    .sort_values("risco_pct", ascending=True)
                )
                if emp_viz.empty:
                    st.info("Nenhuma operadora atingiu o mínimo de 1.000 voos neste recorte de filtros.")
                else:
                    emp_viz["nome"] = emp_viz["icao_empresa"].map(label_airline)
                    emp_bar_colors = [risk_color(float(v)) for v in emp_viz["risco_pct"]]

                    fig_emp = go.Figure(
                        go.Bar(
                            x=emp_viz["risco_pct"],
                            y=emp_viz["nome"],
                            orientation="h",
                            marker_color=emp_bar_colors,
                            text=emp_viz["risco_pct"].map(lambda v: fmt_pt_pct(v, 2)),
                            textposition="outside",
                            textfont={"family": FONT_MONO, "size": 10.5, "color": COLORS["text_secondary"]},
                            customdata=np.stack([emp_viz["voos"], emp_viz["cancel_pct"]], axis=-1),
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "Risco: %{x:.2f}%<br>"
                                "Cancelamento: %{customdata[1]:.2f}%<br>"
                                "Voos: %{customdata[0]:,}<extra></extra>"
                            ),
                        )
                    )
                    fig_emp.update_layout(
                        title="Risco por Operadora (≥ 1.000 voos)",
                        xaxis_title="Taxa de Risco (%)",
                    )
                    style_plotly_fig(fig_emp, height=340, show_legend=False, x_grid=True, y_grid=False, margin={"r": 56})
                    fig_emp.update_xaxes(range=[0, float(emp_viz["risco_pct"].max()) * 1.24])
                    render_plotly_chart(fig_emp)

            with col_b:
                orig_viz = (
                    df_filt.groupby("icao_origem", as_index=False)
                    .agg(
                        voos=("alvo_risco", "size"),
                        risco_pct=("alvo_risco", lambda s: 100.0 * float(s.mean())),
                    )
                    .query("voos >= 3000")
                    .sort_values("risco_pct", ascending=False)
                    .head(10)
                    .sort_values("risco_pct", ascending=True)
                )
                if orig_viz.empty:
                    st.info("Nenhum aeroporto de origem atingiu o mínimo de 3.000 voos neste recorte de filtros.")
                else:
                    orig_viz["nome"] = orig_viz["icao_origem"].map(label_airport)
                    orig_bar_colors = [risk_color(float(v)) for v in orig_viz["risco_pct"]]

                    fig_orig = go.Figure(
                        go.Bar(
                            x=orig_viz["risco_pct"],
                            y=orig_viz["nome"],
                            orientation="h",
                            marker_color=orig_bar_colors,
                            text=orig_viz["risco_pct"].map(lambda v: fmt_pt_pct(v, 2)),
                            textposition="outside",
                            textfont={"family": FONT_MONO, "size": 10.5, "color": COLORS["text_secondary"]},
                            customdata=orig_viz["voos"],
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "Risco: %{x:.2f}%<br>"
                                "Voos: %{customdata:,}<extra></extra>"
                            ),
                        )
                    )
                    fig_orig.update_layout(
                        title="Top 10 Origens por Risco (≥ 3.000 voos)",
                        xaxis_title="Taxa de Risco (%)",
                    )
                    style_plotly_fig(fig_orig, height=340, show_legend=False, x_grid=True, y_grid=False, margin={"r": 56})
                    fig_orig.update_xaxes(range=[0, float(orig_viz["risco_pct"].max()) * 1.24])
                    render_plotly_chart(fig_orig)

            st.markdown(
                f'<div class="av-footnote">TELEMETRIA DO RECORTE ATUAL // Atraso médio nos voos realizados: '
                f'<strong>{html.escape(atraso_med_str)}</strong> · Amostra: <strong>{fmt_pt_int(total_voos)}</strong> voos</div>',
                unsafe_allow_html=True,
            )

    # =========================================================================
    # ABA 2: SIMULADOR DE RISCO DE VOO
    # =========================================================================
    with tab_sim:
        render_section_header(
            kicker="Pre-Flight Risk Inference",
            title="Simulador de Risco Operacional Antes da Decolagem",
            subtitle=(
                "Combina o classificador calibrado LightGBM (Isotonic) para probabilidade de atraso >30 min "
                "ou cancelamento com a Regressão Linear OLS (HC3) para estimativa de atraso médio esperado."
            ),
        )

        top_emp_opts = emp_stats.head(8)["icao_empresa"].tolist()
        top_orig_opts = orig_stats.head(25)["icao_origem"].tolist()

        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            sim_emp = st.selectbox("Companhia Aérea", options=top_emp_opts, index=0, format_func=label_airline)
            sim_orig = st.selectbox("Aeroporto de Origem", options=top_orig_opts, index=0, format_func=label_airport)
        with s2:
            dest_opts = [a for a in top_orig_opts if a != sim_orig]
            # Default comercial real (ex.: SBRJ quando origem = SBGR) em vez de SBGR->SBSP
            preferred_dest = "SBRJ" if sim_orig != "SBRJ" else "SBGR"
            default_dest_idx = dest_opts.index(preferred_dest) if preferred_dest in dest_opts else 0
            sim_dest = st.selectbox(
                "Aeroporto de Destino",
                options=dest_opts,
                index=default_dest_idx,
                format_func=label_airport,
            )
            sim_date = st.date_input(
                "Data Prevista do Voo",
                value=date(2025, 12, 18),
                min_value=date(2025, 1, 1),
                max_value=date(2027, 12, 31),
            )
        with s3:
            sim_hora = st.slider("Horário Previsto de Partida (h)", min_value=0, max_value=23, value=19)
            sim_assentos = st.number_input("Assentos da Aeronave", min_value=9, max_value=400, value=174, step=10)

        rota_key = f"{sim_orig}->{sim_dest}"
        pred_res = predict_single_flight(
            lgbm_bundle=lgbm_bundle,
            ols_params=ols_params,
            store=feature_store,
            icao_empresa=sim_emp,
            icao_origem=sim_orig,
            icao_destino=sim_dest,
            flight_date=sim_date,
            hora_partida=sim_hora,
            numero_assentos=float(sim_assentos),
        )

        pct_risco = 100.0 * pred_res.prob_calibrada
        bar_color = risk_color(pct_risco)
        if pct_risco < RISK_LOW_MAX:
            nivel, tone = "BAIXO RISCO OPERACIONAL", "ok"
            rec = "Operação dentro da faixa mais estável do histórico. Conexões padrão (60 min) são adequadas."
        elif pct_risco < RISK_MOD_MAX:
            nivel, tone = "RISCO MODERADO", "warn"
            rec = "Atenção moderada a atrasos em cadeia. Recomenda-se margem de conexão de pelo menos 90 minutos."
        else:
            nivel, tone = "ALTO RISCO OPERACIONAL", "danger"
            rec = (
                "Alta probabilidade de atraso relevante (>30 min) ou cancelamento. "
                "Priorize voos matutinos ou reserve margem mínima de 2h para conexões críticas."
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        gauge_max = max(35.0, math.ceil(pct_risco / 5.0) * 5.0 + 5.0)
        g_col, info_col = st.columns([1.0, 1.35], gap="large")
        with g_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pct_risco,
                    number={
                        "suffix": "%",
                        "valueformat": ".1f",
                        "font": {"family": FONT_MONO, "size": 34, "color": COLORS["text_primary"]},
                    },
                    title={
                        "text": "RISCO CALIBRADO",
                        "font": {"family": FONT_MONO, "size": 11, "color": COLORS["text_muted"]},
                    },
                    gauge={
                        "axis": {
                            "range": [0, gauge_max],
                            "tickwidth": 1,
                            "tickcolor": COLORS["text_secondary"],
                            "tickfont": {"family": FONT_MONO, "size": 11, "color": COLORS["text_secondary"]},
                        },
                        "bgcolor": COLORS["bg_surface"],
                        "borderwidth": 1,
                        "bordercolor": COLORS["border_subtle"],
                        "bar": {"color": bar_color, "thickness": 0.72},
                        "steps": [
                            {"range": [0, 8], "color": "rgba(16, 185, 129, 0.10)"},
                            {"range": [8, 14], "color": "rgba(245, 158, 11, 0.12)"},
                            {"range": [14, gauge_max], "color": "rgba(239, 68, 68, 0.14)"},
                        ],
                        "threshold": {
                            "line": {"color": COLORS["accent_primary"], "width": 2},
                            "thickness": 0.85,
                            "value": base_taxa_risco,
                        },
                    },
                )
            )
            style_plotly_fig(fig_gauge, height=280, show_legend=False, margin={"t": 46, "b": 12, "l": 28, "r": 28})
            render_plotly_chart(fig_gauge)

        with info_col:
            atraso_str = (
                f"{fmt_pt_num(max(0.0, pred_res.atraso_esperado_min), 1)}m"
                if pred_res.atraso_esperado_min is not None
                else "N/D"
            )
            render_kpi_strip(
                [
                    {
                        "label": "Prob. Calibrada",
                        "value": fmt_pt_pct(pct_risco, 1),
                        "sub": f"{fmt_pt_pp(pct_risco - base_taxa_risco, 1)} vs média BR",
                        "value_tone": "risk" if tone == "danger" else ("warn" if tone == "warn" else "ok"),
                        "sub_tone": "risk" if pct_risco > base_taxa_risco else "ok",
                    },
                    {
                        "label": "Atraso Esperado (OLS)",
                        "value": atraso_str,
                        "sub": "Regressão HC3 (realizados)",
                    },
                    {
                        "label": "Duração Prevista",
                        "value": f"{fmt_pt_int(pred_res.duracao_prevista_min)}m",
                        "sub": f"Rota {sim_orig} → {sim_dest}",
                    },
                ]
            )
            render_diagnostic_panel(status_label=f"DIAGNÓSTICO // {nivel}", body=rec, tone=tone)
            if pred_res.used_route_fallback and pred_res.route_fallback_reason:
                st.markdown(
                    f'<div class="av-fallback-badge">AVISO DE FALLBACK // {html.escape(pred_res.route_fallback_reason)}</div>',
                    unsafe_allow_html=True,
                )
            snapshot_tag = (
                f"SNAPSHOT 30D MAIS RECENTE ({pred_res.feature_date_ref.strftime('%d/%m/%Y')})"
                if pred_res.is_latest_snapshot
                else f"JANELA MÓVEL 30D ATÉ {pred_res.feature_date_ref.strftime('%d/%m/%Y')}"
            )
            st.markdown(
                f'<div class="av-footnote">SINAIS 30D ({html.escape(snapshot_tag)}) // '
                f'Companhia <strong>{html.escape(sim_emp)}</strong>: {fmt_pt_pct(100.0 * pred_res.taxa_risco_empresa_30d, 1)} · '
                f'Origem <strong>{html.escape(sim_orig)}</strong>: {fmt_pt_pct(100.0 * pred_res.taxa_risco_origem_30d, 1)} · '
                f'Rota <strong>{html.escape(rota_key)}</strong>: {fmt_pt_pct(100.0 * pred_res.taxa_risco_rota_30d, 1)} · '
                f'Congest. ({sim_hora:02d}h): <strong>{fmt_pt_num(pred_res.voos_origem_hora, 1)}</strong> voos/h</div>',
                unsafe_allow_html=True,
            )

    # =========================================================================
    # ABA 3: DRIVERS ESTATÍSTICOS (EXPLICABILIDADE)
    # =========================================================================
    with tab_drivers:
        render_section_header(
            kicker="Statistical Inference & Explainability",
            title="Fatores Estatisticamente Significativos de Atraso e Cancelamento",
            subtitle=(
                "Estimativas paramétricas ajustadas (GLM Binomial e OLS HC3 treinados em Jan–Ago, controlando "
                "pelas taxas móveis 30d — por isso Alta Temporada exibe OR ajustado de 1,06x vs. OR bruto anual de 1,54x na EDA) "
                "combinadas à importância por ganho de informação do LightGBM."
            ),
        )

        pretty_names = {
            "faixa_noite": "Horário: Noite (vs. Manhã)",
            "faixa_tarde": "Horário: Tarde (vs. Manhã)",
            "faixa_madrugada": "Horário: Madrugada (vs. Manhã)",
            "fim_de_semana": "Fim de Semana",
            "feriado": "Feriado Nacional",
            "vespera_feriado": "Véspera/Pós-Feriado",
            "alta_temporada": "Alta Temporada (Jan/Jul/Dez)",
            "hub_origem": "Origem em Grande Hub",
            "hub_destino": "Destino em Grande Hub",
            "emp_ACN": "Operadora: Azul Conecta (vs. GOL)",
            "emp_AZU": "Operadora: Azul (vs. GOL)",
            "emp_TAM": "Operadora: LATAM (vs. GOL)",
            "emp_OUTRAS": "Operadora: Regionais/Outras (vs. GOL)",
            "voos_origem_hora": "Congestionamento (+1 voo/h na origem)",
        }

        c_or, c_ols = st.columns(2, gap="large")
        with c_or:
            or_plot = glm_or[glm_or["feature"].isin(pretty_names)].copy()
            or_plot["label"] = or_plot["feature"].map(pretty_names)
            or_plot = or_plot.sort_values("odds_ratio", ascending=True)
            # Paleta consistente e daltonismo-safe: vermelho/laranja (risco >= 1) vs azul (protetor < 1)
            or_colors = [COLORS["risk_high"] if v >= 1.0 else COLORS["accent_primary"] for v in or_plot["odds_ratio"]]

            fig_or = go.Figure(
                go.Scatter(
                    x=or_plot["odds_ratio"],
                    y=or_plot["label"],
                    mode="markers+text",
                    marker={"color": or_colors, "size": 9, "line": {"color": COLORS["bg_canvas"], "width": 1}},
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": (or_plot["or_ic95_high"] - or_plot["odds_ratio"]).to_numpy(),
                        "arrayminus": (or_plot["odds_ratio"] - or_plot["or_ic95_low"]).to_numpy(),
                        "color": COLORS["text_secondary"],
                        "thickness": 1.6,
                        "width": 4,
                    },
                    text=or_plot["odds_ratio"].map(lambda v: f" {fmt_pt_num(v, 2)}x"),
                    textposition="middle right",
                    textfont={"family": FONT_MONO, "size": 10, "color": COLORS["text_secondary"]},
                    customdata=np.stack([or_plot["or_ic95_low"], or_plot["or_ic95_high"], or_plot["p_value"]], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Odds Ratio: %{x:.3f}x<br>"
                        "IC 95%: [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<br>"
                        "p-valor: %{customdata[2]:.2e}<extra></extra>"
                    ),
                )
            )
            fig_or.add_vline(x=1.0, line_dash="dot", line_color=COLORS["text_muted"], line_width=1.2)
            fig_or.update_layout(
                title="Forest Plot — Odds Ratios GLM (Escala Log, IC 95%)",
                xaxis_title="Razão de Chances (OR, escala log)",
            )
            style_plotly_fig(fig_or, height=450, show_legend=False, x_grid=True, y_grid=False, margin={"r": 56})
            fig_or.update_xaxes(type="log")
            render_plotly_chart(fig_or)

        with c_ols:
            ols_plot = ols_coef[ols_coef["feature"].isin(pretty_names)].copy()
            ols_plot["label"] = ols_plot["feature"].map(pretty_names)
            ols_plot = ols_plot.sort_values("beta_min", ascending=True)
            ols_colors = [COLORS["risk_mod"] if v >= 0.0 else COLORS["accent_primary"] for v in ols_plot["beta_min"]]

            fig_ols = go.Figure(
                go.Scatter(
                    x=ols_plot["beta_min"],
                    y=ols_plot["label"],
                    mode="markers+text",
                    marker={"color": ols_colors, "size": 9, "line": {"color": COLORS["bg_canvas"], "width": 1}},
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": (ols_plot["ic95_high"] - ols_plot["beta_min"]).to_numpy(),
                        "arrayminus": (ols_plot["beta_min"] - ols_plot["ic95_low"]).to_numpy(),
                        "color": COLORS["text_secondary"],
                        "thickness": 1.6,
                        "width": 4,
                    },
                    text=ols_plot["beta_min"].map(lambda v: f" {fmt_pt_num(v, 2, signed=True)}m"),
                    textposition="middle right",
                    textfont={"family": FONT_MONO, "size": 10, "color": COLORS["text_secondary"]},
                    customdata=np.stack([ols_plot["ic95_low"], ols_plot["ic95_high"], ols_plot["p_value"]], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Efeito (β): %{x:+.2f} min<br>"
                        "IC 95%: [%{customdata[0]:+.2f}, %{customdata[1]:+.2f}]<br>"
                        "p-valor: %{customdata[2]:.2e}<extra></extra>"
                    ),
                )
            )
            fig_ols.add_vline(x=0.0, line_dash="dot", line_color=COLORS["text_muted"], line_width=1.2)
            fig_ols.update_layout(
                title="Forest Plot — Efeito no Atraso OLS HC3 (IC 95%)",
                xaxis_title="Minutos Extras na Partida (β)",
            )
            style_plotly_fig(fig_ols, height=450, show_legend=False, x_grid=True, y_grid=False, margin={"r": 64})
            fig_ols.update_yaxes(ticklabelstandoff=8)
            render_plotly_chart(fig_ols)

        lgbm_pretty = {
            "taxa_risco_rota_30d": "Risco Histórico da Rota (30d)",
            "taxa_risco_origem_30d": "Risco Histórico da Origem (30d)",
            "taxa_risco_empresa_30d": "Risco Histórico da Operadora (30d)",
            "atraso_medio_rota_30d": "Atraso Médio da Rota (30d)",
            "atraso_medio_origem_30d": "Atraso Médio da Origem (30d)",
            "atraso_medio_empresa_30d": "Atraso Médio da Operadora (30d)",
            "vol_voos_origem_30d": "Volume de Voos na Origem (30d)",
            "voos_origem_hora": "Congestionamento Horário (Origem)",
            "hora_partida": "Hora Prevista de Partida",
            "dia_semana": "Dia da Semana",
            "duracao_prevista_min": "Duração Prevista do Voo (min)",
            "numero_assentos": "Número de Assentos",
            "icao_origem": "Aeroporto de Origem (ICAO)",
            "icao_destino": "Aeroporto de Destino (ICAO)",
            "icao_empresa": "Companhia Aérea (ICAO)",
            "faixa_horaria": "Faixa Horária",
            "alta_temporada": "Alta Temporada (Jan/Jul/Dez)",
            "fim_de_semana": "Fim de Semana",
            "feriado": "Feriado Nacional",
            "vespera_feriado": "Véspera/Pós-Feriado",
            "hub_origem": "Origem em Grande Hub",
            "hub_destino": "Destino em Grande Hub",
        }
        top_imp = feat_imp.head(10).sort_values("importance_gain", ascending=True).copy()
        top_imp["label"] = top_imp["feature"].map(lambda f: lgbm_pretty.get(str(f), str(f)))
        fig_imp = go.Figure(
            go.Bar(
                x=top_imp["importance_gain"],
                y=top_imp["label"],
                orientation="h",
                marker_color=COLORS["accent_primary"],
                text=top_imp["importance_gain"].map(fmt_pt_int),
                textposition="outside",
                textfont={"family": FONT_MONO, "size": 10, "color": COLORS["text_secondary"]},
                hovertemplate="<b>%{y}</b><br>Information Gain: %{x:,.1f}<extra></extra>",
            )
        )
        fig_imp.update_layout(
            title="Top 10 Variáveis — LightGBM (Information Gain)",
            xaxis_title="Ganho Total",
        )
        style_plotly_fig(fig_imp, height=340, show_legend=False, x_grid=True, y_grid=False, margin={"r": 68})
        fig_imp.update_xaxes(range=[0, float(top_imp["importance_gain"].max()) * 1.18])
        render_plotly_chart(fig_imp)

    # =========================================================================
    # ABA 4: SAÚDE DO MODELO & MONITORAMENTO DE DRIFT (PSI)
    # =========================================================================
    with tab_drift:
        render_section_header(
            kicker="Model Governance & Stability Telemetry",
            title="Calibração Out-of-Time & Monitoramento de Drift Mensal (PSI)",
            subtitle=(
                "Acompanhamento de estabilidade populacional (baseline: treino Jan–Ago) e degradação de calibração "
                "na transição entre baixa temporada e pico de dezembro."
            ),
        )

        sel_cal = metrics["frente_b_classificacao"].get("selected_calibrator", "platt")
        lgb_cal = metrics["frente_b_classificacao"][f"lgbm_{sel_cal}"]
        lgb_raw = metrics["frente_b_classificacao"]["lgbm_raw"]
        ols_pos_m = metrics["frente_a_regressao"]["ols_hc3_clipped_pos"]
        log_m = metrics["frente_a_regressao"]["log_ols_duan"]
        ece_red = 100.0 * (1.0 - lgb_cal["test"]["ece"] / lgb_raw["test"]["ece"])

        pico_mon = monitoring.loc[monitoring["psi_prob_lgbm_cal"].idxmax()]
        pico_psi_val = float(pico_mon["psi_prob_lgbm_cal"])
        pico_psi_mes = str(pico_mon["ano_mes"])
        pico_real_pct = float(pico_mon["taxa_real_pct"])
        pico_prev_pct = float(pico_mon["prob_media_lgbm_cal_pct"])
        pico_gap_pp = float(pico_mon["gap_calibracao_pp"])

        render_kpi_strip(
            [
                {
                    "label": "Brier Score (Teste OOT)",
                    "value": fmt_pt_num(lgb_cal["test"]["brier"], 5),
                    "sub": f"Validação: {fmt_pt_num(lgb_cal['val']['brier'], 5)}",
                },
                {
                    "label": "Erro de Calibração (ECE OOT)",
                    "value": fmt_pt_num(lgb_cal["test"]["ece"], 4),
                    "sub": f"-{fmt_pt_num(ece_red, 0)}% vs LightGBM bruto",
                    "value_tone": "ok",
                    "sub_tone": "ok",
                },
                {
                    "label": "RMSE Atraso Positivo (Log-OLS)",
                    "value": f"{fmt_pt_num(log_m['test_rmse_pos'], 2)}m",
                    "sub": f"MAE {fmt_pt_num(log_m['test_mae_pos'], 2)}m vs OLS clip {fmt_pt_num(ols_pos_m['test_mae_pos'], 2)}m",
                },
                {
                    "label": f"PSI Score Pico ({pico_psi_mes})",
                    "value": fmt_pt_num(pico_psi_val, 4),
                    "sub": "Drift Crítico (≥ 0,25)" if pico_psi_val >= 0.25 else "Atenção (≥ 0,10)",
                    "value_tone": "risk" if pico_psi_val >= 0.25 else "warn",
                    "sub_tone": "risk" if pico_psi_val >= 0.25 else "warn",
                },
            ]
        )

        render_briefing(
            header="Governance Alert // Estabilidade Sazonal & Política de Retreino",
            items=[
                (
                    "Estabilidade em Baixa Temporada (Set–Nov)",
                    ('O modelo calibrado manteve aderência rigorosa entre risco real e previsto, com gap de calibração '
                    'inferior a <span class="av-num-ok">0,5 p.p.</span> ao longo de todo o outono/primavera.'),
                ),
                (
                    f"Choque Sazonal ({pico_psi_mes} — Out-of-Time)",
                    (f'Em {html.escape(pico_psi_mes)}, o risco real saltou para <span class="av-num-risk">{fmt_pt_pct(pico_real_pct, 2)}</span> contra '
                    f'<span class="av-num">{fmt_pt_pct(pico_prev_pct, 2)}</span> previsto (<span class="av-num-risk">{fmt_pt_pp(pico_gap_pp, 2)}</span>) '
                    f'e o PSI atingiu <span class="av-num-risk">{fmt_pt_num(pico_psi_val, 4)}</span>.'),
                ),
                (
                    "Protocolo Recomendado de MLOps",
                    ('Disparar recalibração (Platt/Isotonic) sempre que <span class="av-num">PSI ≥ 0,10</span> e '
                    'executar retreino em janela móvel de <span class="av-num">12 meses</span> cobrindo dezembro.'),
                ),
            ],
            tone="danger",
        )

        d_left, d_right = st.columns(2, gap="large")
        with d_left:
            fig_cal = go.Figure()
            fig_cal.add_vrect(
                x0="2025-11",
                x1="2025-12",
                fillcolor="rgba(59, 130, 246, 0.08)",
                line_width=0,
                annotation_text="Teste OOT",
                annotation_position="top left",
                annotation_font={"family": FONT_MONO, "size": 10, "color": COLORS["text_muted"]},
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=monitoring["ano_mes"],
                    y=monitoring["taxa_real_pct"],
                    mode="lines+markers",
                    name="Risco Real Observado (%)",
                    line={"color": COLORS["risk_high"], "width": 2.4},
                    marker={"size": 6, "color": COLORS["risk_high"]},
                    hovertemplate="<b>%{x}</b><br>Real: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=monitoring["ano_mes"],
                    y=monitoring["prob_media_lgbm_cal_pct"],
                    mode="lines+markers",
                    name="Prob. Média Prevista (%)",
                    line={"color": COLORS["accent_primary"], "width": 2.2, "dash": "dot"},
                    marker={"size": 6, "color": COLORS["accent_primary"]},
                    hovertemplate="<b>%{x}</b><br>Previsto: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cal.update_layout(
                title="Calibração Mensal: Real vs. Previsto",
                yaxis_title="Taxa (%)",
                hovermode="x unified",
            )
            style_plotly_fig(fig_cal, height=380, show_legend=True)
            fig_cal.update_xaxes(type="category")
            fig_cal.update_yaxes(rangemode="tozero")
            render_plotly_chart(fig_cal)

        with d_right:
            fig_psi = px.bar(
                monitoring,
                x="ano_mes",
                y="psi_prob_lgbm_cal",
                color="status_psi_score",
                color_discrete_map={
                    "Estável": COLORS["status_ok"],
                    "Atenção (Drift Moderado)": COLORS["risk_mod"],
                    "Crítico (Drift Severo)": COLORS["risk_high"],
                },
                title="PSI do Score por Mês",
                labels={"ano_mes": "", "psi_prob_lgbm_cal": "PSI Score", "status_psi_score": ""},
            )
            fig_psi.update_traces(
                hovertemplate="<b>%{x}</b><br>PSI Score: %{y:.4f}<extra></extra>"
            )
            fig_psi.add_hline(
                y=0.10,
                line_dash="dot",
                line_color=COLORS["risk_mod"],
                line_width=1.2,
                annotation_text="Atenção (0,10)",
                annotation_position="top right",
                annotation_font={"family": FONT_MONO, "size": 10, "color": COLORS["risk_mod"]},
            )
            fig_psi.add_hline(
                y=0.25,
                line_dash="dot",
                line_color=COLORS["risk_high"],
                line_width=1.2,
                annotation_text="Crítico (0,25)",
                annotation_position="top right",
                annotation_font={"family": FONT_MONO, "size": 10, "color": COLORS["risk_high"]},
            )
            style_plotly_fig(fig_psi, height=380, show_legend=True)
            fig_psi.update_xaxes(type="category")
            render_plotly_chart(fig_psi)

        render_section_header(
            kicker="Monthly Telemetry Ledger",
            title="Tabela Consolidada de Desempenho e Estabilidade (2025)",
        )
        mon_table = monitoring[
            [
                "ano_mes",
                "split",
                "temporada",
                "voos",
                "taxa_real_pct",
                "prob_media_lgbm_cal_pct",
                "gap_calibracao_pp",
                "roc_auc_lgbm",
                "brier_lgbm_cal",
                "psi_prob_lgbm_cal",
                "status_psi_score",
            ]
        ].copy()
        mon_table["voos_fmt"] = mon_table["voos"].map(fmt_pt_int)
        mon_table["real_fmt"] = mon_table["taxa_real_pct"].map(lambda v: fmt_pt_pct(v, 2))
        mon_table["prev_fmt"] = mon_table["prob_media_lgbm_cal_pct"].map(lambda v: fmt_pt_pct(v, 2))
        mon_table["gap_fmt"] = mon_table["gap_calibracao_pp"].map(lambda v: fmt_pt_pp(v, 2))
        mon_table["auc_fmt"] = mon_table["roc_auc_lgbm"].map(lambda v: fmt_pt_num(v, 4))
        mon_table["brier_fmt"] = mon_table["brier_lgbm_cal"].map(lambda v: fmt_pt_num(v, 5))
        mon_table["psi_fmt"] = mon_table["psi_prob_lgbm_cal"].map(lambda v: fmt_pt_num(v, 4))

        st.dataframe(
            mon_table[
                [
                    "ano_mes",
                    "split",
                    "temporada",
                    "voos_fmt",
                    "real_fmt",
                    "prev_fmt",
                    "gap_fmt",
                    "auc_fmt",
                    "brier_fmt",
                    "psi_fmt",
                    "status_psi_score",
                ]
            ].rename(
                columns={
                    "ano_mes": "Mês",
                    "split": "Split",
                    "temporada": "Temporada",
                    "voos_fmt": "Voos",
                    "real_fmt": "Real (%)",
                    "prev_fmt": "Previsto (%)",
                    "gap_fmt": "Gap (p.p.)",
                    "auc_fmt": "ROC-AUC",
                    "brier_fmt": "Brier",
                    "psi_fmt": "PSI Score",
                    "status_psi_score": "Status",
                }
            ),
            width="stretch",
            hide_index=True,
        )


if __name__ == "__main__":
    main()
