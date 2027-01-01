"""Plataforma de Aviation Intelligence & Operational Analytics — ANAC VRA 2025.

Dashboard executivo desenvolvido em Streamlit + Plotly sobre a camada `gold`
(AWS S3 + DuckDB), preservando integralmente toda a lógica estatística,
modelagem calibrada e monitoramento de drift (PSI).

Uso:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import holidays
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Garante que a raiz do projeto esteja no sys.path quando executado via `streamlit run`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.design_system import (  # noqa: E402
    COLORS,
    FONT_MONO,
    FONT_SANS,
    inject_design_system_css,
    register_plotly_template,
    render_briefing,
    render_diagnostic_panel,
    render_kpi_strip,
    render_masthead,
    render_section_header,
    style_plotly_fig,
)
from src.features.build_features import MAIN_HUBS  # noqa: E402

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
    route_stats = (
        preds.assign(rota=preds["icao_origem"] + "->" + preds["icao_destino"])
        .groupby("rota", as_index=False)
        .agg(
            taxa_risco=("alvo_risco", "mean"),
            atraso_medio=("alvo_atraso_min", "mean"),
            duracao_media=("duracao_prevista_min", "mean"),
            voos=("alvo_risco", "size"),
        )
    )

    return {
        "preds": preds,
        "monitoring": monitoring,
        "metrics": metrics,
        "glm_or": glm_or,
        "ols_coef": ols_coef,
        "feat_imp": feat_imp,
        "emp_stats": emp_stats,
        "orig_stats": orig_stats,
        "route_stats": route_stats,
    }


@st.cache_resource(show_spinner="Carregando modelos calibrados...")
def load_models() -> tuple[dict, dict]:
    lgbm_bundle = joblib.load(ROOT_DIR / "models/lgbm_calibrated.joblib")
    ols_params = json.loads((ROOT_DIR / "models/ols_params.json").read_text(encoding="utf-8"))
    return lgbm_bundle, ols_params


def predict_single_flight(
    lgbm_bundle: dict,
    ols_params: dict,
    icao_empresa: str,
    icao_origem: str,
    icao_destino: str,
    flight_date: date,
    hora_partida: int,
    duracao_prevista_min: float,
    numero_assentos: float,
    voos_origem_hora: float,
    taxa_risco_emp: float,
    atraso_emp: float,
    taxa_risco_orig: float,
    atraso_orig: float,
    taxa_risco_rota: float,
    atraso_rota: float,
    vol_origem_30d: float,
) -> tuple[float, float]:
    """Retorna (probabilidade_calibrada, atraso_esperado_min_ols) para um voo simulado."""
    mes = flight_date.month
    dia_semana = flight_date.weekday()
    fim_de_semana = int(dia_semana >= 5)
    alta_temporada = int(mes in (1, 7, 12))
    hub_origem = int(icao_origem in MAIN_HUBS)
    hub_destino = int(icao_destino in MAIN_HUBS)

    br_hols = set(holidays.Brazil(years=[flight_date.year]).keys())
    feriado = int(flight_date in br_hols)
    vespera_feriado = int(
        (not feriado)
        and (
            (flight_date - timedelta(days=1)) in br_hols
            or (flight_date + timedelta(days=1)) in br_hols
        )
    )

    if hora_partida <= 5:
        faixa = "madrugada"
    elif hora_partida <= 11:
        faixa = "manha"
    elif hora_partida <= 17:
        faixa = "tarde"
    else:
        faixa = "noite"

    row_dict = {
        "hora_partida": float(hora_partida),
        "dia_semana": float(dia_semana),
        "mes": float(mes),
        "fim_de_semana": float(fim_de_semana),
        "alta_temporada": float(alta_temporada),
        "feriado": float(feriado),
        "vespera_feriado": float(vespera_feriado),
        "duracao_prevista_min": float(duracao_prevista_min),
        "numero_assentos": float(numero_assentos),
        "hub_origem": float(hub_origem),
        "hub_destino": float(hub_destino),
        "voos_origem_hora": float(voos_origem_hora),
        "taxa_risco_empresa_30d": float(taxa_risco_emp),
        "atraso_medio_empresa_30d": float(atraso_emp),
        "taxa_risco_origem_30d": float(taxa_risco_orig),
        "atraso_medio_origem_30d": float(atraso_orig),
        "taxa_risco_rota_30d": float(taxa_risco_rota),
        "atraso_medio_rota_30d": float(atraso_rota),
        "vol_voos_origem_30d": float(vol_origem_30d),
        "icao_empresa": icao_empresa,
        "icao_origem": icao_origem,
        "icao_destino": icao_destino,
        "faixa_horaria": faixa,
    }
    X_lgb = pd.DataFrame([row_dict])
    for col in lgbm_bundle["cat_cols"]:
        X_lgb[col] = pd.Categorical(X_lgb[col], categories=lgbm_bundle["cat_categories"][col])

    p_raw = float(lgbm_bundle["lgbm"].predict_proba(X_lgb)[:, 1][0])
    cal = lgbm_bundle["calibrator"]
    if lgbm_bundle["calibrator_name"] == "isotonic":
        p_cal = float(cal.predict([p_raw])[0])
    else:
        eps = 1e-6
        logit = np.log(np.clip(p_raw, eps, 1 - eps) / (1 - np.clip(p_raw, eps, 1 - eps)))
        p_cal = float(cal.predict_proba([[logit]])[:, 1][0])

    ols_features = {
        "const": 1.0,
        "fim_de_semana": float(fim_de_semana),
        "alta_temporada": float(alta_temporada),
        "feriado": float(feriado),
        "vespera_feriado": float(vespera_feriado),
        "duracao_prevista_min": float(duracao_prevista_min),
        "numero_assentos": float(numero_assentos),
        "hub_origem": float(hub_origem),
        "hub_destino": float(hub_destino),
        "voos_origem_hora": float(voos_origem_hora),
        "taxa_risco_empresa_30d": float(taxa_risco_emp),
        "atraso_medio_empresa_30d": float(atraso_emp),
        "taxa_risco_origem_30d": float(taxa_risco_orig),
        "atraso_medio_origem_30d": float(atraso_orig),
        "taxa_risco_rota_30d": float(taxa_risco_rota),
        "atraso_medio_rota_30d": float(atraso_rota),
        "faixa_madrugada": float(faixa == "madrugada"),
        "faixa_tarde": float(faixa == "tarde"),
        "faixa_noite": float(faixa == "noite"),
        "emp_TAM": float(icao_empresa == "TAM"),
        "emp_AZU": float(icao_empresa == "AZU"),
        "emp_ACN": float(icao_empresa == "ACN"),
        "emp_OUTRAS": float(icao_empresa not in ("TAM", "AZU", "GLO", "ACN")),
    }
    params = ols_params["params"]
    atraso_esp = sum(params.get(col, 0.0) * ols_features.get(col, 0.0) for col in ols_params["columns"])
    return float(np.clip(p_cal, 0.0, 1.0)), float(atraso_esp)


def main() -> None:
    inject_design_system_css()
    register_plotly_template()

    data = load_dashboard_data()
    lgbm_bundle, ols_params = load_models()

    preds: pd.DataFrame = data["preds"]
    monitoring: pd.DataFrame = data["monitoring"]
    metrics: dict = data["metrics"]
    glm_or: pd.DataFrame = data["glm_or"]
    ols_coef: pd.DataFrame = data["ols_coef"]
    feat_imp: pd.DataFrame = data["feat_imp"]
    emp_stats: pd.DataFrame = data["emp_stats"]
    orig_stats: pd.DataFrame = data["orig_stats"]
    route_stats: pd.DataFrame = data["route_stats"]

    # =========================================================================
    # SIDEBAR — FILTROS OPERACIONAIS AGRUPADOS
    # =========================================================================
    with st.sidebar:
        st.markdown(
            '<div class="av-sidebar-brand">AERO<span>INTEL</span> // CONTROLES</div>',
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
            """
            <div class="av-sidebar-group">Arquitetura & Telemetria</div>
            <div class="av-sidebar-meta">
                FONTE: <strong>ANAC VRA 2025</strong><br>
                BASE: <strong>789.695 voos domésticos</strong><br>
                DATA LAKE: <strong>AWS S3 (raw/silver/gold)</strong><br>
                ENGINE SQL: <strong>DuckDB httpfs + aws</strong><br>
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
            taxa_risco = 100.0 * df_filt["alvo_risco"].mean()
            taxa_cancel = 100.0 * df_filt["voo_cancelado"].mean()
            atraso_med = float(df_filt.loc[~df_filt["voo_cancelado"], "alvo_atraso_min"].mean())
            risco_dez = float(monitoring.loc[monitoring["mes"] == 12, "taxa_real_pct"].iloc[0])

            render_kpi_strip(
                [
                    {
                        "label": "Voos Domésticos Analisados",
                        "value": f"{total_voos:,}".replace(",", "."),
                        "sub": f"Atraso médio realizados: {atraso_med:.1f} min",
                    },
                    {
                        "label": "Risco (>30m ou Cancel.)",
                        "value": f"{taxa_risco:.2f}%",
                        "sub": f"{taxa_risco - 9.02:+.2f} p.p. vs média anual (9,02%)",
                        "value_tone": "risk" if taxa_risco > 11.0 else ("warn" if taxa_risco > 9.2 else ""),
                        "sub_tone": "risk" if taxa_risco > 11.0 else ("ok" if taxa_risco < 8.5 else ""),
                    },
                    {
                        "label": "Taxa de Cancelamento",
                        "value": f"{taxa_cancel:.2f}%",
                        "sub": "Média nacional 2025: 1,77%",
                    },
                    {
                        "label": "Pico Sazonal (Dezembro)",
                        "value": f"{risco_dez:.2f}%",
                        "sub": f"+{risco_dez - 9.02:.2f} p.p. acima da média",
                        "value_tone": "risk",
                        "sub_tone": "risk",
                    },
                ]
            )

            render_briefing(
                header="Executive Intelligence Briefing // Principais Achados (Base Completa 2025)",
                items=[
                    (
                        "Efeito Cascata Diário",
                        'Voos no período noturno (<span class="av-num-risk">11,13%</span>) apresentam '
                        '<span class="av-num">2x</span> mais risco que na madrugada (<span class="av-num">5,46%</span>) '
                        'e <span class="av-num">+50%</span> de chance de falha em relação à manhã '
                        '(<span class="av-num">OR = 1,50</span>).',
                    ),
                    (
                        "Choque de Alta Temporada",
                        'Meses de pico (Jan, Jul, Dez) elevam a chance de atraso relevante ou cancelamento em '
                        '<span class="av-num-risk">+54%</span> (<span class="av-num">OR = 1,54</span>), atingindo '
                        '<span class="av-num-risk">17,99%</span> em dezembro.',
                    ),
                    (
                        "Concentração em Hubs & Operadoras",
                        'Guarulhos (<span class="av-num">SBGR</span>, <span class="av-num-risk">12,21%</span>) lidera o risco '
                        'entre grandes hubs. Entre as maiores operadoras, a GOL (<span class="av-num-ok">6,94%</span>) '
                        'registra a menor taxa de falhas.',
                    ),
                ],
                tone="neutral",
            )

            col_left, col_right = st.columns([1.35, 1.0], gap="large")

            with col_left:
                mensal = (
                    df_filt.groupby("mes", as_index=False)
                    .agg(
                        voos=("alvo_risco", "size"),
                        risco_pct=("alvo_risco", lambda s: 100.0 * s.mean()),
                        cancel_pct=("voo_cancelado", lambda s: 100.0 * s.mean()),
                    )
                    .sort_values("mes")
                )
                mensal["mes_nome"] = mensal["mes"].map(MES_NOMES)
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
                    text=mensal["risco_pct"].map(lambda v: f"{v:.1f}%"),
                    custom_data=["voos", "cancel_pct"],
                    title="Evolução Mensal do Risco Operacional (>30 min ou Cancelamento)",
                    labels={"mes_nome": "", "risco_pct": "Taxa de Risco (%)", "categoria": ""},
                )
                fig_mes.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(family=FONT_MONO, size=10, color=COLORS["text_secondary"]),
                    hovertemplate=(
                        "<b>%{x}/2025</b><br>"
                        "Risco: %{y:.2f}%<br>"
                        "Cancelamento: %{customdata[1]:.2f}%<br>"
                        "Voos: %{customdata[0]:,}<extra></extra>"
                    ),
                )
                fig_mes.add_hline(
                    y=9.02,
                    line_dash="dot",
                    line_color=COLORS["accent_primary"],
                    line_width=1.2,
                )
                fig_mes.add_annotation(
                    x="Mai",
                    y=9.02,
                    text="Média anual 9,02%",
                    showarrow=False,
                    yshift=10,
                    font=dict(family=FONT_MONO, size=10, color=COLORS["accent_primary"]),
                    bgcolor="rgba(9, 11, 16, 0.78)",
                    borderpad=3,
                )
                style_plotly_fig(fig_mes, height=380, show_legend=True)
                fig_mes.update_yaxes(range=[0, max(22.5, float(mensal["risco_pct"].max()) * 1.25)])
                st.plotly_chart(fig_mes, use_container_width=True, theme=None)

            with col_right:
                faixa_df = (
                    df_filt.groupby("faixa_horaria", as_index=False)
                    .agg(
                        voos=("alvo_risco", "size"),
                        risco_pct=("alvo_risco", lambda s: 100.0 * s.mean()),
                    )
                )
                ordem = ["madrugada", "manha", "tarde", "noite"]
                faixa_df["faixa_horaria"] = pd.Categorical(faixa_df["faixa_horaria"], categories=ordem, ordered=True)
                faixa_df = faixa_df.sort_values("faixa_horaria")
                faixa_df["label"] = faixa_df["faixa_horaria"].astype(str).map(FAIXA_LABELS)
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
                        text=faixa_df["risco_pct"].map(lambda v: f"{v:.2f}%"),
                        textposition="outside",
                        textfont=dict(family=FONT_MONO, size=11, color=COLORS["text_primary"]),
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
                style_plotly_fig(fig_faixa, height=360, show_legend=False)
                fig_faixa.update_yaxes(range=[0, max(13.5, float(faixa_df["risco_pct"].max()) * 1.22)])
                st.plotly_chart(fig_faixa, use_container_width=True, theme=None)

            col_a, col_b = st.columns(2, gap="large")
            with col_a:
                emp_viz = (
                    df_filt.groupby("icao_empresa", as_index=False)
                    .agg(
                        voos=("alvo_risco", "size"),
                        risco_pct=("alvo_risco", lambda s: 100.0 * s.mean()),
                        cancel_pct=("voo_cancelado", lambda s: 100.0 * s.mean()),
                    )
                    .query("voos >= 1000")
                    .sort_values("risco_pct", ascending=True)
                )
                emp_viz["nome"] = emp_viz["icao_empresa"].map(label_airline)
                emp_bar_colors = [
                    COLORS["risk_high"] if v >= 15.0 else (COLORS["risk_mod"] if v >= 9.2 else COLORS["neutral_bar_hi"])
                    for v in emp_viz["risco_pct"]
                ]

                fig_emp = go.Figure(
                    go.Bar(
                        x=emp_viz["risco_pct"],
                        y=emp_viz["nome"],
                        orientation="h",
                        marker_color=emp_bar_colors,
                        text=emp_viz["risco_pct"].map(lambda v: f"{v:.2f}%"),
                        textposition="outside",
                        textfont=dict(family=FONT_MONO, size=10.5, color=COLORS["text_secondary"]),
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
                    title="Risco Operacional por Operadora (≥ 1.000 voos)",
                    xaxis_title="Taxa de Risco (%)",
                )
                style_plotly_fig(fig_emp, height=340, show_legend=False, x_grid=True, y_grid=False, margin=dict(r=48))
                if not emp_viz.empty:
                    fig_emp.update_xaxes(range=[0, float(emp_viz["risco_pct"].max()) * 1.18])
                st.plotly_chart(fig_emp, use_container_width=True, theme=None)

            with col_b:
                orig_viz = (
                    df_filt.groupby("icao_origem", as_index=False)
                    .agg(
                        voos=("alvo_risco", "size"),
                        risco_pct=("alvo_risco", lambda s: 100.0 * s.mean()),
                    )
                    .query("voos >= 3000")
                    .sort_values("risco_pct", ascending=False)
                    .head(10)
                    .sort_values("risco_pct", ascending=True)
                )
                orig_viz["nome"] = orig_viz["icao_origem"].map(label_airport)
                orig_bar_colors = [
                    COLORS["risk_high"] if v >= 11.0 else (COLORS["risk_mod"] if v >= 9.5 else COLORS["neutral_bar"])
                    for v in orig_viz["risco_pct"]
                ]

                fig_orig = go.Figure(
                    go.Bar(
                        x=orig_viz["risco_pct"],
                        y=orig_viz["nome"],
                        orientation="h",
                        marker_color=orig_bar_colors,
                        text=orig_viz["risco_pct"].map(lambda v: f"{v:.2f}%"),
                        textposition="outside",
                        textfont=dict(family=FONT_MONO, size=10.5, color=COLORS["text_secondary"]),
                        customdata=orig_viz["voos"],
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Risco: %{x:.2f}%<br>"
                            "Voos: %{customdata:,}<extra></extra>"
                        ),
                    )
                )
                fig_orig.update_layout(
                    title="Top 10 Aeroportos de Origem por Risco (≥ 3.000 voos)",
                    xaxis_title="Taxa de Risco (%)",
                )
                style_plotly_fig(fig_orig, height=340, show_legend=False, x_grid=True, y_grid=False, margin=dict(r=48))
                if not orig_viz.empty:
                    fig_orig.update_xaxes(range=[0, float(orig_viz["risco_pct"].max()) * 1.18])
                st.plotly_chart(fig_orig, use_container_width=True, theme=None)

            st.markdown(
                f'<div class="av-footnote">TELEMETRIA DO RECORTE ATUAL // Atraso médio nos voos realizados: '
                f'<strong>{atraso_med:.1f} min</strong> · Amostra: <strong>{total_voos:,}</strong> voos</div>'.replace(",", "."),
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
            sim_dest = st.selectbox("Aeroporto de Destino", options=dest_opts, index=0, format_func=label_airport)
            sim_date = st.date_input(
                "Data Prevista do Voo",
                value=date(2025, 12, 18),
                min_value=date(2025, 1, 1),
                max_value=date(2027, 12, 31),
            )
        with s3:
            sim_hora = st.slider("Horário Previsto de Partida (h)", min_value=0, max_value=23, value=19)
            sim_assentos = st.number_input("Assentos da Aeronave", min_value=9, max_value=400, value=174, step=10)

        # Estatísticas históricas idênticas à lógica original
        emp_row = emp_stats.loc[emp_stats["icao_empresa"] == sim_emp].iloc[0]
        orig_row = orig_stats.loc[orig_stats["icao_origem"] == sim_orig].iloc[0]
        rota_key = f"{sim_orig}->{sim_dest}"
        rota_match = route_stats.loc[route_stats["rota"] == rota_key]

        if not rota_match.empty:
            taxa_rota = float(rota_match["taxa_risco"].iloc[0])
            atraso_rota = float(rota_match["atraso_medio"].iloc[0])
            duracao_est = float(rota_match["duracao_media"].iloc[0])
        else:
            taxa_rota = float(orig_row["taxa_risco"])
            atraso_rota = float(orig_row["atraso_medio"])
            duracao_est = 105.0

        prob_risco, atraso_ols = predict_single_flight(
            lgbm_bundle=lgbm_bundle,
            ols_params=ols_params,
            icao_empresa=sim_emp,
            icao_origem=sim_orig,
            icao_destino=sim_dest,
            flight_date=sim_date,
            hora_partida=sim_hora,
            duracao_prevista_min=duracao_est,
            numero_assentos=float(sim_assentos),
            voos_origem_hora=float(orig_row["voos_hora_medio"]),
            taxa_risco_emp=float(emp_row["taxa_risco"]),
            atraso_emp=float(emp_row["atraso_medio"]),
            taxa_risco_orig=float(orig_row["taxa_risco"]),
            atraso_orig=float(orig_row["atraso_medio"]),
            taxa_risco_rota=taxa_rota,
            atraso_rota=atraso_rota,
            vol_origem_30d=float(orig_row["voos"]) / 12.0,
        )

        pct_risco = 100.0 * prob_risco
        if pct_risco < 8.0:
            nivel, tone, bar_color = "BAIXO RISCO OPERACIONAL", "ok", COLORS["status_ok"]
            rec = "Operação dentro da faixa mais estável do histórico. Conexões padrão (60 min) são adequadas."
        elif pct_risco < 14.0:
            nivel, tone, bar_color = "RISCO MODERADO", "warn", COLORS["risk_mod"]
            rec = "Atenção moderada a atrasos em cadeia. Recomenda-se margem de conexão de pelo menos 90 minutos."
        else:
            nivel, tone, bar_color = "ALTO RISCO OPERACIONAL", "danger", COLORS["risk_high"]
            rec = (
                "Alta probabilidade de atraso relevante (>30 min) ou cancelamento. "
                "Priorize voos matutinos ou reserve margem mínima de 2h para conexões críticas."
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        g_col, info_col = st.columns([1.0, 1.35], gap="large")
        with g_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pct_risco,
                    number={
                        "suffix": "%",
                        "valueformat": ".1f",
                        "font": {"family": FONT_MONO, "size": 38, "color": COLORS["text_primary"]},
                    },
                    title={
                        "text": "PROBABILIDADE CALIBRADA DE RISCO",
                        "font": {"family": FONT_MONO, "size": 11, "color": COLORS["text_muted"]},
                    },
                    gauge={
                        "axis": {
                            "range": [0, 35],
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
                            {"range": [14, 35], "color": "rgba(239, 68, 68, 0.14)"},
                        ],
                        "threshold": {
                            "line": {"color": COLORS["accent_primary"], "width": 2},
                            "thickness": 0.85,
                            "value": 9.02,
                        },
                    },
                )
            )
            style_plotly_fig(fig_gauge, height=280, show_legend=False, margin=dict(t=42, b=10, l=24, r=24))
            st.plotly_chart(fig_gauge, use_container_width=True, theme=None)

        with info_col:
            render_kpi_strip(
                [
                    {
                        "label": "Prob. Calibrada",
                        "value": f"{pct_risco:.1f}%",
                        "sub": f"{pct_risco - 9.02:+.1f} p.p. vs média BR",
                        "value_tone": "risk" if tone == "danger" else ("warn" if tone == "warn" else "ok"),
                        "sub_tone": "risk" if pct_risco > 9.02 else "ok",
                    },
                    {
                        "label": "Atraso Esperado (OLS)",
                        "value": f"{max(0.0, atraso_ols):.1f}m",
                        "sub": "Regressão HC3 (realizados)",
                    },
                    {
                        "label": "Duração Prevista",
                        "value": f"{duracao_est:.0f}m",
                        "sub": f"Rota {sim_orig} → {sim_dest}",
                    },
                ]
            )
            render_diagnostic_panel(status_label=f"DIAGNÓSTICO // {nivel}", body=rec, tone=tone)
            st.markdown(
                f'<div class="av-footnote">SINAIS HISTÓRICOS (ZERO LEAKAGE) // '
                f'Companhia <strong>{sim_emp}</strong>: {100 * emp_row["taxa_risco"]:.1f}% · '
                f'Origem <strong>{sim_orig}</strong>: {100 * orig_row["taxa_risco"]:.1f}% · '
                f'Rota <strong>{rota_key}</strong>: {100 * taxa_rota:.1f}%</div>',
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
                "Estimativas paramétricas (GLM Binomial e OLS com erros-padrão robustos HC3) "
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
            or_colors = [COLORS["risk_high"] if v >= 1.0 else COLORS["status_ok"] for v in or_plot["odds_ratio"]]

            fig_or = go.Figure(
                go.Bar(
                    x=or_plot["odds_ratio"],
                    y=or_plot["label"],
                    orientation="h",
                    marker_color=or_colors,
                    text=or_plot["odds_ratio"].map(lambda v: f"{v:.2f}x"),
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(family=FONT_MONO, size=10, color=COLORS["text_secondary"]),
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
                title="Odds Ratios — GLM Binomial (1.0 = Neutro)",
                xaxis_title="Razão de Chances (OR)",
            )
            style_plotly_fig(fig_or, height=450, show_legend=False, x_grid=True, y_grid=False, margin=dict(r=64))
            fig_or.update_xaxes(range=[0, float(or_plot["odds_ratio"].max()) * 1.28])
            st.plotly_chart(fig_or, use_container_width=True, theme=None)

        with c_ols:
            ols_plot = ols_coef[ols_coef["feature"].isin(pretty_names)].copy()
            ols_plot["label"] = ols_plot["feature"].map(pretty_names)
            ols_plot = ols_plot.sort_values("beta_min", ascending=True)
            ols_colors = [COLORS["risk_mod"] if v >= 0.0 else COLORS["accent_primary"] for v in ols_plot["beta_min"]]

            fig_ols = go.Figure(
                go.Bar(
                    x=ols_plot["beta_min"],
                    y=ols_plot["label"],
                    orientation="h",
                    marker_color=ols_colors,
                    text=ols_plot["beta_min"].map(lambda v: f"{v:+.2f}m"),
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(family=FONT_MONO, size=10, color=COLORS["text_secondary"]),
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
                title="Impacto Médio no Atraso — OLS (Erros Robustos HC3)",
                xaxis_title="Minutos Extras na Partida (β)",
            )
            style_plotly_fig(fig_ols, height=450, show_legend=False, x_grid=True, y_grid=False, margin=dict(r=68))
            min_b, max_b = float(ols_plot["beta_min"].min()), float(ols_plot["beta_min"].max())
            fig_ols.update_xaxes(range=[min_b * 2.25, max_b * 1.35])
            fig_ols.update_yaxes(ticklabelstandoff=8)
            st.plotly_chart(fig_ols, use_container_width=True, theme=None)

        top_imp = feat_imp.head(10).sort_values("importance_gain", ascending=True)
        fig_imp = go.Figure(
            go.Bar(
                x=top_imp["importance_gain"],
                y=top_imp["feature"],
                orientation="h",
                marker_color=COLORS["accent_primary"],
                text=top_imp["importance_gain"].map(lambda v: f"{v:,.0f}".replace(",", ".")),
                textposition="outside",
                textfont=dict(family=FONT_MONO, size=10, color=COLORS["text_secondary"]),
                hovertemplate="<b>%{y}</b><br>Information Gain: %{x:,.1f}<extra></extra>",
            )
        )
        fig_imp.update_layout(
            title="Top 10 Variáveis mais Relevantes — LightGBM (Information Gain)",
            xaxis_title="Ganho Total",
        )
        style_plotly_fig(fig_imp, height=320, show_legend=False, x_grid=True, y_grid=False, margin=dict(r=60))
        fig_imp.update_xaxes(range=[0, float(top_imp["importance_gain"].max()) * 1.16])
        st.plotly_chart(fig_imp, use_container_width=True, theme=None)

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

        lgb_cal = metrics["frente_b_classificacao"]["lgbm_isotonic"]
        lgb_raw = metrics["frente_b_classificacao"]["lgbm_raw"]
        ols_m = metrics["frente_a_regressao"]["ols_hc3"]
        log_m = metrics["frente_a_regressao"]["log_ols_duan"]
        ece_red = 100.0 * (1.0 - lgb_cal["test"]["ece"] / lgb_raw["test"]["ece"])

        render_kpi_strip(
            [
                {
                    "label": "Brier Score (Teste OOT)",
                    "value": f"{lgb_cal['test']['brier']:.5f}",
                    "sub": f"Validação: {lgb_cal['val']['brier']:.5f}",
                },
                {
                    "label": "Erro de Calibração (ECE OOT)",
                    "value": f"{lgb_cal['test']['ece']:.4f}",
                    "sub": f"-{ece_red:.0f}% vs LightGBM bruto",
                    "value_tone": "ok",
                    "sub_tone": "ok",
                },
                {
                    "label": "MAE Regressão (Log-OLS OOT)",
                    "value": f"{log_m['test_mae_pos']:.2f}m",
                    "sub": f"vs {ols_m['test_mae']:.2f}m no OLS HC3",
                },
                {
                    "label": "PSI Score em Dezembro",
                    "value": "0.7130",
                    "sub": "Drift Crítico (>= 0.25)",
                    "value_tone": "risk",
                    "sub_tone": "risk",
                },
            ]
        )

        render_briefing(
            header="Governance Alert // Estabilidade Sazonal & Política de Retreino",
            items=[
                (
                    "Estabilidade em Baixa Temporada (Set–Nov)",
                    'O modelo calibrado manteve aderência rigorosa entre risco real e previsto, com gap de calibração '
                    'inferior a <span class="av-num-ok">0,5 p.p.</span> ao longo de todo o outono/primavera.',
                ),
                (
                    "Choque de Dezembro (Out-of-Time)",
                    'Em dezembro, o risco real saltou para <span class="av-num-risk">17,99%</span> contra '
                    '<span class="av-num">13,04%</span> previsto (<span class="av-num-risk">+4,95 p.p.</span>) '
                    'e o PSI atingiu <span class="av-num-risk">0,7130</span>.',
                ),
                (
                    "Protocolo Recomendado de MLOps",
                    'Disparar recalibração (Platt/Isotonic) sempre que <span class="av-num">PSI ≥ 0,10</span> e '
                    'executar retreino em janela móvel de <span class="av-num">12 meses</span> cobrindo dezembro.',
                ),
            ],
            tone="danger",
        )

        d_left, d_right = st.columns(2, gap="large")
        with d_left:
            fig_cal = go.Figure()
            fig_cal.add_vrect(
                x0="2025-10",
                x1="2025-12",
                fillcolor="rgba(59, 130, 246, 0.06)",
                line_width=0,
                annotation_text="Teste OOT",
                annotation_position="top left",
                annotation_font=dict(family=FONT_MONO, size=10, color=COLORS["text_muted"]),
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=monitoring["ano_mes"],
                    y=monitoring["taxa_real_pct"],
                    mode="lines+markers",
                    name="Risco Real Observado (%)",
                    line=dict(color=COLORS["risk_high"], width=2.4),
                    marker=dict(size=6, color=COLORS["risk_high"]),
                    hovertemplate="<b>%{x}</b><br>Real: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=monitoring["ano_mes"],
                    y=monitoring["prob_media_lgbm_cal_pct"],
                    mode="lines+markers",
                    name="Prob. Média Prevista (%)",
                    line=dict(color=COLORS["accent_primary"], width=2.2, dash="dot"),
                    marker=dict(size=6, color=COLORS["accent_primary"]),
                    hovertemplate="<b>%{x}</b><br>Previsto: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cal.update_layout(
                title="Calibração Mensal: Risco Real vs. Probabilidade Prevista",
                yaxis_title="Taxa (%)",
            )
            style_plotly_fig(fig_cal, height=360, show_legend=True)
            st.plotly_chart(fig_cal, use_container_width=True, theme=None)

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
                title="Population Stability Index (PSI) do Score por Mês",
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
                annotation_text="Atenção (0.10)",
                annotation_position="top left",
                annotation_font=dict(family=FONT_MONO, size=10, color=COLORS["risk_mod"]),
            )
            fig_psi.add_hline(
                y=0.25,
                line_dash="dot",
                line_color=COLORS["risk_high"],
                line_width=1.2,
                annotation_text="Crítico (0.25)",
                annotation_position="top left",
                annotation_font=dict(family=FONT_MONO, size=10, color=COLORS["risk_high"]),
            )
            style_plotly_fig(fig_psi, height=380, show_legend=True)
            st.plotly_chart(fig_psi, use_container_width=True, theme=None)

        render_section_header(
            kicker="Monthly Telemetry Ledger",
            title="Tabela Consolidada de Desempenho e Estabilidade (2025)",
        )
        st.dataframe(
            monitoring[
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
            ].rename(
                columns={
                    "ano_mes": "Mês",
                    "split": "Split",
                    "temporada": "Temporada",
                    "voos": "Voos",
                    "taxa_real_pct": "Real (%)",
                    "prob_media_lgbm_cal_pct": "Previsto (%)",
                    "gap_calibracao_pp": "Gap (p.p.)",
                    "roc_auc_lgbm": "ROC-AUC",
                    "brier_lgbm_cal": "Brier",
                    "psi_prob_lgbm_cal": "PSI Score",
                    "status_psi_score": "Status",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
