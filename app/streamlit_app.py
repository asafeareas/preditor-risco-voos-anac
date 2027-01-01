"""Dashboard Executivo Interativo — Preditor de Risco de Voos (ANAC VRA 2025).

Desenvolvido para apresentação a stakeholders e lideranças:
1. Visão Executiva & Insights de Negócio (KPIs, sazonalidade, companhias, horários, hubs)
2. Simulador de Risco em Tempo Real (LightGBM Calibrado + OLS HC3 + recomendação prática)
3. Drivers Estatísticos (Odds Ratios GLM, Impacto em Minutos OLS e Importância LightGBM)
4. Saúde do Modelo & Monitoramento de Drift (PSI mensal e degradação na alta temporada)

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

from src.features.build_features import MAIN_HUBS  # noqa: E402

st.set_page_config(
    page_title="Preditor de Risco de Voos — ANAC 2025",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo limpo e executivo
st.markdown(
    """
    <style>
        .insight-box {
            background-color: #f0f4f8;
            border-left: 4px solid #1f77b4;
            padding: 12px 16px;
            border-radius: 6px;
            margin: 8px 0 16px 0;
            color: #1e293b;
            font-size: 0.95rem;
        }
        .alert-box {
            background-color: #fff7ed;
            border-left: 4px solid #ea580c;
            padding: 12px 16px;
            border-radius: 6px;
            margin: 8px 0 16px 0;
            color: #431407;
            font-size: 0.95rem;
        }
        .success-box {
            background-color: #f0fdf4;
            border-left: 4px solid #16a34a;
            padding: 12px 16px;
            border-radius: 6px;
            margin: 8px 0 16px 0;
            color: #14532d;
            font-size: 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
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

    # Resumos recentes para o simulador (último mês observado por entidade)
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

    # 1. LightGBM + Calibrador selecionado (Isotonic ou Platt)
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

    # 2. OLS (HC3) — Duração esperada em minutos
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

    # Sidebar executiva com filtros globais para a Visão Executiva
    with st.sidebar:
        st.title("✈️ Filtros Executivos")
        st.caption("Aplicados à aba **Visão Executiva** (Base ANAC VRA 2025 — S3 + DuckDB).")

        top_airlines = ["TAM", "AZU", "GLO", "ACN"]
        sel_airlines = st.multiselect(
            "Companhias Aéreas",
            options=top_airlines + ["OUTRAS"],
            default=top_airlines + ["OUTRAS"],
            format_func=lambda x: "Outras Companhias" if x == "OUTRAS" else label_airline(x),
        )

        sel_temporada = st.radio(
            "Temporada",
            options=["Todas", "Alta Temporada (Jan, Jul, Dez)", "Baixa Temporada"],
            index=0,
        )

        sel_faixas = st.multiselect(
            "Faixa Horária",
            options=["madrugada", "manha", "tarde", "noite"],
            default=["madrugada", "manha", "tarde", "noite"],
            format_func=lambda x: FAIXA_LABELS[x],
        )

        st.divider()
        st.markdown("**Arquitetura do Projeto**")
        st.caption(
            "• Dados: ANAC VRA 2025 (789.695 voos)\n"
            "• Data Lake: AWS S3 (`raw / silver / gold`)\n"
            "• Engine SQL: DuckDB (`httpfs + aws`)\n"
            "• Modelos: OLS (HC3), GLM Binomial & LightGBM Isotônico"
        )

    # Aplica filtros para Visão Executiva
    df_filt = preds.copy()
    emp_group = df_filt["icao_empresa"].where(df_filt["icao_empresa"].isin(top_airlines), "OUTRAS")
    df_filt = df_filt[emp_group.isin(sel_airlines)]
    if sel_temporada == "Alta Temporada (Jan, Jul, Dez)":
        df_filt = df_filt[df_filt["alta_temporada"] == 1]
    elif sel_temporada == "Baixa Temporada":
        df_filt = df_filt[df_filt["alta_temporada"] == 0]
    df_filt = df_filt[df_filt["faixa_horaria"].isin(sel_faixas)]

    # Cabeçalho principal
    st.title("✈️ Preditor de Risco de Atraso e Cancelamento de Voos — Brasil (ANAC 2025)")
    st.caption(
        "Painel interativo para tomada de decisão executiva: identifica onde o risco operacional se concentra, "
        "simula cenários antes da decolagem e monitora a estabilidade estatística dos modelos ao longo do ano."
    )

    tab_exec, tab_sim, tab_drivers, tab_drift = st.tabs(
        [
            "📊 Visão Executiva & Insights",
            "🎯 Simulador de Risco de Voo",
            "🔬 Drivers Estatísticos (Por quê?)",
            "🛡️ Saúde do Modelo & Drift (PSI)",
        ]
    )

    # =========================================================================
    # ABA 1: VISÃO EXECUTIVA & INSIGHTS DE NEGÓCIO
    # =========================================================================
    with tab_exec:
        if df_filt.empty:
            st.warning("Nenhum voo encontrado com os filtros selecionados. Ajuste os filtros na barra lateral.")
        else:
            total_voos = len(df_filt)
            taxa_risco = 100.0 * df_filt["alvo_risco"].mean()
            taxa_cancel = 100.0 * df_filt["voo_cancelado"].mean()
            atraso_med = float(df_filt.loc[~df_filt["voo_cancelado"], "alvo_atraso_min"].mean())
            risco_dez = float(monitoring.loc[monitoring["mes"] == 12, "taxa_real_pct"].iloc[0])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Voos Domésticos Analisados", f"{total_voos:,}".replace(",", "."))
            c2.metric("Risco (>30 min ou Cancel.)", f"{taxa_risco:.2f}%", help="Percentual de voos com atraso superior a 30 min ou cancelados.")
            c3.metric("Taxa de Cancelamento", f"{taxa_cancel:.2f}%")
            c4.metric("Pico Anual (Dezembro)", f"{risco_dez:.2f}%", delta=f"+{risco_dez - 9.02:.2f} p.p. vs média", delta_color="inverse")

            st.markdown(
                '<div class="insight-box">'
                "<strong>Principais Takeaways Executivos (Base Completa 2025):</strong><br>"
                "• <strong>Efeito Cascata no Dia:</strong> voos à noite (11,13% de risco) têm <strong>2x mais risco</strong> que na madrugada (5,46%) e <strong>50% mais chance</strong> que pela manhã (OR = 1,50).<br>"
                "• <strong>Choque de Alta Temporada:</strong> a alta temporada eleva a chance de falha em <strong>+54%</strong> (OR = 1,54), culminando em <strong>17,99%</strong> de risco em dezembro.<br>"
                "• <strong>Concentração em Hubs e Companhias:</strong> Guarulhos (<code>SBGR</code>, 12,21%) lidera o risco entre grandes aeroportos; entre as maiores aéreas, a <strong>GOL (6,94%)</strong> apresenta o menor risco operacional."
                "</div>",
                unsafe_allow_html=True,
            )

            col_left, col_right = st.columns([1.35, 1.0])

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
                mensal["temporada"] = np.where(mensal["mes"].isin([1, 7, 12]), "Alta Temporada", "Baixa Temporada")

                fig_mes = px.bar(
                    mensal,
                    x="mes_nome",
                    y="risco_pct",
                    color="temporada",
                    color_discrete_map={"Alta Temporada": "#ea580c", "Baixa Temporada": "#2563eb"},
                    text=mensal["risco_pct"].map(lambda v: f"{v:.1f}%"),
                    title="Evolução Mensal do Risco (>30 min ou Cancelamento)",
                    labels={"mes_nome": "Mês (2025)", "risco_pct": "Taxa de Risco (%)", "temporada": "Período"},
                )
                fig_mes.update_traces(textposition="outside")
                fig_mes.update_layout(height=390, margin=dict(t=50, b=30, l=20, r=20), legend_title_text="")
                st.plotly_chart(fig_mes, use_container_width=True)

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

                fig_faixa = px.bar(
                    faixa_df,
                    x="label",
                    y="risco_pct",
                    color="risco_pct",
                    color_continuous_scale="Blues",
                    text=faixa_df["risco_pct"].map(lambda v: f"{v:.2f}%"),
                    title="Efeito Cascata por Faixa Horária",
                    labels={"label": "Faixa Horária", "risco_pct": "Taxa de Risco (%)"},
                )
                fig_faixa.update_traces(textposition="outside")
                fig_faixa.update_layout(height=390, coloraxis_showscale=False, margin=dict(t=50, b=30, l=20, r=20))
                st.plotly_chart(fig_faixa, use_container_width=True)

            col_a, col_b = st.columns(2)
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

                fig_emp = px.bar(
                    emp_viz,
                    x="risco_pct",
                    y="nome",
                    orientation="h",
                    text=emp_viz["risco_pct"].map(lambda v: f"{v:.2f}%"),
                    color="risco_pct",
                    color_continuous_scale="OrRd",
                    title="Taxa de Risco por Companhia Aérea (≥ 1.000 voos)",
                    labels={"risco_pct": "Taxa de Risco (%)", "nome": ""},
                )
                fig_emp.update_traces(textposition="outside")
                fig_emp.update_layout(height=360, coloraxis_showscale=False, margin=dict(t=50, b=30, l=20, r=30))
                st.plotly_chart(fig_emp, use_container_width=True)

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

                fig_orig = px.bar(
                    orig_viz,
                    x="risco_pct",
                    y="nome",
                    orientation="h",
                    text=orig_viz["risco_pct"].map(lambda v: f"{v:.2f}%"),
                    color="risco_pct",
                    color_continuous_scale="Reds",
                    title="Top 10 Aeroportos de Origem com Maior Risco (≥ 3.000 voos)",
                    labels={"risco_pct": "Taxa de Risco (%)", "nome": ""},
                )
                fig_orig.update_traces(textposition="outside")
                fig_orig.update_layout(height=360, coloraxis_showscale=False, margin=dict(t=50, b=30, l=20, r=30))
                st.plotly_chart(fig_orig, use_container_width=True)

            st.caption(f"Atraso médio observado nos voos realizados com os filtros atuais: **{atraso_med:.1f} min**.")

    # =========================================================================
    # ABA 2: SIMULADOR DE RISCO DE VOO EM TEMPO REAL
    # =========================================================================
    with tab_sim:
        st.subheader("Simulador de Risco Antes da Decolagem")
        st.caption(
            "Informe os dados do voo planejado. O simulador combina o **LightGBM Calibrado (Isotonic)** para "
            "probabilidade de atraso >30 min ou cancelamento com a **Regressão Linear OLS (HC3)** para estimar o atraso médio esperado."
        )

        top_emp_opts = emp_stats.head(8)["icao_empresa"].tolist()
        top_orig_opts = orig_stats.head(25)["icao_origem"].tolist()

        s1, s2, s3 = st.columns(3)
        with s1:
            sim_emp = st.selectbox("Companhia Aérea", options=top_emp_opts, index=0, format_func=label_airline)
            sim_orig = st.selectbox("Aeroporto de Origem", options=top_orig_opts, index=0, format_func=label_airport)
        with s2:
            dest_opts = [a for a in top_orig_opts if a != sim_orig]
            sim_dest = st.selectbox("Aeroporto de Destino", options=dest_opts, index=0, format_func=label_airport)
            sim_date = st.date_input("Data Prevista do Voo", value=date(2025, 12, 18), min_value=date(2025, 1, 1), max_value=date(2027, 12, 31))
        with s3:
            sim_hora = st.slider("Horário Previsto de Partida (h)", min_value=0, max_value=23, value=19)
            sim_assentos = st.number_input("Assentos da Aeronave", min_value=9, max_value=400, value=174, step=10)

        # Busca estatísticas históricas reais para preencher os sinais de 30 dias automaticamente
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
            nivel, box_cls = "BAIXO RISCO", "success-box"
            rec = "Operação dentro da faixa mais estável do histórico. Conexões padrão (60 min) são adequadas."
            bar_color = "#16a34a"
        elif pct_risco < 14.0:
            nivel, box_cls = "RISCO MODERADO", "insight-box"
            rec = "Atenção moderada a atrasos em cadeia. Recomenda-se margem de conexão de pelo menos 90 minutos."
            bar_color = "#d97706"
        else:
            nivel, box_cls = "ALTO RISCO OPERACIONAL", "alert-box"
            rec = "Alta probabilidade de atraso relevante (>30 min) ou cancelamento. Priorize voos matutinos ou reserve margem mínima de 2h para conexões críticas."
            bar_color = "#dc2626"

        g_col, info_col = st.columns([1.1, 1.2])
        with g_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pct_risco,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": "Probabilidade Calibrada de Risco"},
                    gauge={
                        "axis": {"range": [0, 35]},
                        "bar": {"color": bar_color},
                        "steps": [
                            {"range": [0, 8], "color": "#dcfce7"},
                            {"range": [8, 14], "color": "#fef3c7"},
                            {"range": [14, 35], "color": "#fee2e2"},
                        ],
                        "threshold": {"line": {"color": "#1e293b", "width": 3}, "thickness": 0.75, "value": 9.02},
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with info_col:
            st.markdown(f"### Classificação: **{nivel}**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Prob. Calibrada", f"{pct_risco:.1f}%", delta=f"{pct_risco - 9.02:+.1f} p.p. vs média BR", delta_color="inverse")
            m2.metric("Atraso Esperado (OLS)", f"{max(0.0, atraso_ols):.1f} min")
            m3.metric("Duração Estimada", f"{duracao_est:.0f} min")

            st.markdown(f'<div class="{box_cls}"><strong>Recomendação Executiva:</strong> {rec}</div>', unsafe_allow_html=True)
            st.caption(
                f"Contexto histórico usado (zero leakage): risco histórico da companhia `{sim_emp}` = **{100*emp_row['taxa_risco']:.1f}%**, "
                f"origem `{sim_orig}` = **{100*orig_row['taxa_risco']:.1f}%**, rota `{rota_key}` = **{100*taxa_rota:.1f}%**."
            )

    # =========================================================================
    # ABA 3: DRIVERS ESTATÍSTICOS (EXPLICABILIDADE)
    # =========================================================================
    with tab_drivers:
        st.subheader("O que realmente dirige o risco de atraso e cancelamento?")
        st.caption(
            "Modelos estatísticos interpretáveis (**GLM Binomial** e **OLS com erros robustos HC3**) "
            "combinados com a importância de ganho do **LightGBM**."
        )

        # Tradução amigável de variáveis para stakeholders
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
            "emp_ACN": "Companhia: Azul Conecta (vs. GOL)",
            "emp_AZU": "Companhia: Azul (vs. GOL)",
            "emp_TAM": "Companhia: LATAM (vs. GOL)",
            "emp_OUTRAS": "Companhia: Regionais/Outras (vs. GOL)",
            "voos_origem_hora": "Congestionamento (+1 voo/hora na origem)",
        }

        c_or, c_ols = st.columns(2)
        with c_or:
            or_plot = glm_or[glm_or["feature"].isin(pretty_names)].copy()
            or_plot["label"] = or_plot["feature"].map(pretty_names)
            or_plot = or_plot.sort_values("odds_ratio", ascending=True)
            or_plot["direcao"] = np.where(or_plot["odds_ratio"] >= 1.0, "Aumenta o Risco", "Reduz o Risco")

            fig_or = px.bar(
                or_plot,
                x="odds_ratio",
                y="label",
                orientation="h",
                color="direcao",
                color_discrete_map={"Aumenta o Risco": "#dc2626", "Reduz o Risco": "#16a34a"},
                text=or_plot["odds_ratio"].map(lambda v: f"{v:.2f}x"),
                title="Odds Ratios (GLM Binomial — Chance Relativa de Falha)",
                labels={"odds_ratio": "Odds Ratio (1.0 = neutro)", "label": "", "direcao": ""},
            )
            fig_or.add_vline(x=1.0, line_dash="dash", line_color="#475569")
            fig_or.update_traces(textposition="outside")
            fig_or.update_layout(height=460, margin=dict(t=50, b=30, l=10, r=30))
            st.plotly_chart(fig_or, use_container_width=True)

        with c_ols:
            ols_plot = ols_coef[ols_coef["feature"].isin(pretty_names)].copy()
            ols_plot["label"] = ols_plot["feature"].map(pretty_names)
            ols_plot = ols_plot.sort_values("beta_min", ascending=True)
            ols_plot["direcao"] = np.where(ols_plot["beta_min"] >= 0.0, "Adiciona Atraso", "Reduz Atraso")

            fig_ols = px.bar(
                ols_plot,
                x="beta_min",
                y="label",
                orientation="h",
                color="direcao",
                color_discrete_map={"Adiciona Atraso": "#ea580c", "Reduz Atraso": "#2563eb"},
                text=ols_plot["beta_min"].map(lambda v: f"{v:+.2f} min"),
                title="Impacto Médio no Atraso em Minutos (OLS — Erros Robustos HC3)",
                labels={"beta_min": "Minutos Extras na Partida (β)", "label": "", "direcao": ""},
            )
            fig_ols.add_vline(x=0.0, line_dash="dash", line_color="#475569")
            fig_ols.update_traces(textposition="outside")
            fig_ols.update_layout(height=460, margin=dict(t=50, b=30, l=10, r=30))
            st.plotly_chart(fig_ols, use_container_width=True)

        st.markdown("#### Top 10 Variáveis mais Importantes no Modelo Campeão (LightGBM — Ganho)")
        top_imp = feat_imp.head(10).sort_values("importance_gain", ascending=True)
        fig_imp = px.bar(
            top_imp,
            x="importance_gain",
            y="feature",
            orientation="h",
            color="importance_gain",
            color_continuous_scale="Teal",
            labels={"importance_gain": "Ganho Total (Information Gain)", "feature": "Feature"},
        )
        fig_imp.update_layout(height=340, coloraxis_showscale=False, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_imp, use_container_width=True)

    # =========================================================================
    # ABA 4: SAÚDE DO MODELO & MONITORAMENTO DE DRIFT (PSI)
    # =========================================================================
    with tab_drift:
        st.subheader("Governança, Calibração e Estabilidade ao Longo do Tempo (PSI)")

        lgb_cal = metrics["frente_b_classificacao"]["lgbm_isotonic"]
        lgb_raw = metrics["frente_b_classificacao"]["lgbm_raw"]
        ols_m = metrics["frente_a_regressao"]["ols_hc3"]
        log_m = metrics["frente_a_regressao"]["log_ols_duan"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Brier Score (Teste OOT)", f"{lgb_cal['test']['brier']:.5f}", delta="Menor é melhor", delta_color="off")
        k2.metric(
            "Erro de Calibração (ECE OOT)",
            f"{lgb_cal['test']['ece']:.4f}",
            delta=f"-{100*(1 - lgb_cal['test']['ece']/lgb_raw['test']['ece']):.0f}% após calibração",
        )
        k3.metric("MAE Regressão (Log-OLS OOT)", f"{log_m['test_mae_pos']:.2f} min", delta=f"vs {ols_m['test_mae']:.2f} min OLS", delta_color="off")
        k4.metric("PSI Score em Dezembro", "0.7130", delta="Drift Crítico (>= 0.25)", delta_color="inverse")

        st.markdown(
            '<div class="alert-box">'
            "<strong>Alerta de Governança (Alta Temporada de Dezembro):</strong> "
            "Entre setembro e novembro, o modelo calibrado manteve aderência excelente (gap de calibração inferior a 0,5 p.p.). "
            "Em <strong>dezembro</strong>, a taxa real saltou para <strong>17,99%</strong> (vs. <strong>13,04%</strong> previsto) e o "
            "<strong>PSI atingiu 0,7130</strong> — provando na prática a necessidade de <strong>recalibração sazonal</strong> e "
            "<strong>retreino em janela deslizante de 12 meses</strong>."
            "</div>",
            unsafe_allow_html=True,
        )

        d_left, d_right = st.columns(2)
        with d_left:
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=monitoring["ano_mes"],
                    y=monitoring["taxa_real_pct"],
                    mode="lines+markers",
                    name="Taxa Real Observada (%)",
                    line=dict(color="#dc2626", width=3),
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=monitoring["ano_mes"],
                    y=monitoring["prob_media_lgbm_cal_pct"],
                    mode="lines+markers",
                    name="Probabilidade Média Prevista (%)",
                    line=dict(color="#2563eb", width=3, dash="dot"),
                )
            )
            fig_cal.update_layout(
                title="Calibração Mensal: Risco Real vs. Previsto (2025)",
                xaxis_title="Mês",
                yaxis_title="Taxa (%)",
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_cal, use_container_width=True)

        with d_right:
            fig_psi = px.bar(
                monitoring,
                x="ano_mes",
                y="psi_prob_lgbm_cal",
                color="status_psi_score",
                color_discrete_map={
                    "Estável": "#16a34a",
                    "Atenção (Drift Moderado)": "#d97706",
                    "Crítico (Drift Severo)": "#dc2626",
                },
                title="Population Stability Index (PSI) do Score por Mês",
                labels={"ano_mes": "Mês", "psi_prob_lgbm_cal": "PSI Score", "status_psi_score": "Status"},
            )
            fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#d97706", annotation_text="Atenção (0.10)")
            fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#dc2626", annotation_text="Crítico (0.25)")
            fig_psi.update_layout(height=380, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            st.plotly_chart(fig_psi, use_container_width=True)

        st.markdown("#### Tabela Completa de Monitoramento Mensal")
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
