"""Design System — Plataforma de Aviation Intelligence & Operational Analytics.

Define tokens de cor, escala tipográfica, estilos CSS globais, componentes
editoriais reutilizáveis e template Plotly unificado (inspirado no minimalismo
de precisão do Linear/Vercel e na densidade analítica de terminais financeiros).
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# =============================================================================
# 1. TOKENS DO DESIGN SYSTEM
# =============================================================================

COLORS = {
    # Superfícies (Dark Mode Obsidian / Slate)
    "bg_canvas": "#090B10",
    "bg_surface": "#11141C",
    "bg_surface_elevated": "#161B26",
    "bg_sidebar": "#0C0F16",
    # Bordas & Divisores
    "border_subtle": "#1E2433",
    "border_strong": "#2C3448",
    # Tipografia (text_muted elevado para #8494A7 -> WCAG 2.1 AA >= 5,8:1)
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#8494A7",
    # Paleta Semântica Restrita
    "accent_primary": "#3B82F6",   # Destaque analítico / baseline ativo / efeito protetor
    "neutral_bar": "#475569",      # Barras operacionais neutras
    "neutral_bar_hi": "#64748B",   # Barras operacionais destaque neutro
    "risk_high": "#EF4444",        # Risco alto, drift severo, aumento de falha
    "risk_mod": "#F59E0B",         # Risco moderado, atenção, alta temporada
    "status_ok": "#10B981",        # Estável, baixo risco
    # Gridlines
    "grid": "rgba(148, 163, 184, 0.08)",
    "axis_line": "#232836",
}

# Régua semântica única de risco operacional (corrige UX-06)
RISK_LOW_MAX = 8.0
RISK_MOD_MAX = 14.0


def risk_color(pct: float) -> str:
    """Retorna cor semântica unificada para taxa de risco (%)."""
    if pct >= RISK_MOD_MAX:
        return COLORS["risk_high"]
    if pct >= RISK_LOW_MAX:
        return COLORS["risk_mod"]
    return COLORS["status_ok"]


def risk_tone(pct: float) -> str:
    """Retorna tom semântico unificado (`ok`, `warn`, `risk`) para KPIs."""
    if pct >= RISK_MOD_MAX:
        return "risk"
    if pct >= RISK_LOW_MAX:
        return "warn"
    return "ok"

FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'IBM Plex Mono', 'Consolas', monospace"


# =============================================================================
# 1.1 UTILITÁRIOS DE FORMATAÇÃO NUMÉRICA (100% PT-BR)
# =============================================================================

def fmt_pt_int(value: float) -> str:
    """Formata inteiro com separador de milhar em ponto (padrão PT-BR)."""
    return f"{round(float(value)):,}".replace(",", ".")


def fmt_pt_num(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Formata número decimal com vírgula decimal e ponto de milhar (padrão PT-BR)."""
    if not math.isfinite(float(value)):
        return "N/D"
    spec = f"+,.{decimals}f" if signed else f",.{decimals}f"
    return format(float(value), spec).replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_pt_pct(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Formata percentual em PT-BR (ex.: 9,02%)."""
    if not math.isfinite(float(value)):
        return "N/D"
    return f"{fmt_pt_num(value, decimals=decimals, signed=signed)}%"


def fmt_pt_pp(value: float, decimals: int = 2, signed: bool = True) -> str:
    """Formata diferença em pontos percentuais em PT-BR (ex.: +4,95 p.p.)."""
    if not math.isfinite(float(value)):
        return "N/D"
    return f"{fmt_pt_num(value, decimals=decimals, signed=signed)} p.p."


# =============================================================================
# 2. CSS GLOBAL (STREAMLIT OVERRIDES & COMPONENTES)
# =============================================================================

def inject_design_system_css() -> None:
    """Injeta a folha de estilos do Design System Aviation Intelligence."""
    st.markdown(
        f"""
        <style>
            :root {{
                --av-canvas: {COLORS['bg_canvas']};
                --av-surface: {COLORS['bg_surface']};
                --av-elevated: {COLORS['bg_surface_elevated']};
                --av-sidebar: {COLORS['bg_sidebar']};
                --av-border: {COLORS['border_subtle']};
                --av-border-strong: {COLORS['border_strong']};
                --av-text: {COLORS['text_primary']};
                --av-text-sec: {COLORS['text_secondary']};
                --av-text-muted: {COLORS['text_muted']};
                --av-accent: {COLORS['accent_primary']};
                --av-risk-high: {COLORS['risk_high']};
                --av-risk-mod: {COLORS['risk_mod']};
                --av-ok: {COLORS['status_ok']};
                --av-sans: {FONT_SANS};
                --av-mono: {FONT_MONO};
            }}

            /* Base & Ritmo Vertical */
            html, body, [class*="css"] {{
                font-family: var(--av-sans);
                -webkit-font-smoothing: antialiased;
                font-feature-settings: "cv02", "cv03", "cv04", "cv11";
            }}

            .stApp {{
                background-color: var(--av-canvas);
                color: var(--av-text);
            }}

            /* Compensa header fixo (stHeader ~2.75rem) evitando ocultar o eyebrow */
            .block-container {{
                padding-top: 3.6rem !important;
                padding-bottom: 2.5rem !important;
                padding-left: 2rem !important;
                padding-right: 2rem !important;
                max-width: 1440px;
            }}

            @media (max-width: 1280px) {{
                .block-container {{
                    padding-left: 1.2rem !important;
                    padding-right: 1.2rem !important;
                }}
            }}

            header[data-testid="stHeader"] {{
                background-color: rgba(9, 11, 16, 0.85);
                backdrop-filter: blur(8px);
                border-bottom: 1px solid var(--av-border);
                height: 2.75rem;
            }}

            /* ============================================================
               MASTHEAD / CABEÇALHO EDITORIAL
               ============================================================ */
            .av-masthead {{
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: flex-end;
                gap: 1rem;
                padding: 0.25rem 0 1rem 0;
                border-bottom: 1px solid var(--av-border);
                margin-bottom: 1rem;
            }}
            .av-kicker {{
                font-family: var(--av-mono);
                font-size: 0.7rem;
                font-weight: 500;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                color: var(--av-accent);
                margin-bottom: 0.3rem;
            }}
            .av-title {{
                font-size: 1.55rem;
                font-weight: 600;
                letter-spacing: -0.025em;
                color: var(--av-text);
                line-height: 1.2;
                margin: 0;
            }}
            .av-subtitle {{
                font-size: 0.86rem;
                color: var(--av-text-sec);
                margin-top: 0.3rem;
                max-width: 780px;
                line-height: 1.45;
            }}
            .av-meta-bar {{
                display: flex;
                align-items: center;
                gap: 1.25rem;
                font-family: var(--av-mono);
                font-size: 0.72rem;
                color: var(--av-text-muted);
                padding-bottom: 0.15rem;
            }}
            .av-meta-item strong {{
                color: var(--av-text-sec);
                font-weight: 500;
            }}
            .av-meta-sep {{
                color: var(--av-border-strong);
            }}

            /* ============================================================
               NAVEGAÇÃO POR ABAS (ESTILO LINEAR / VERCEL)
               ============================================================ */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.25rem;
                border-bottom: 1px solid var(--av-border);
                padding-bottom: 0;
                margin-bottom: 1.25rem;
            }}
            .stTabs [data-baseweb="tab"] {{
                height: 2.4rem;
                padding: 0 1rem;
                background-color: transparent !important;
                border: none !important;
                border-bottom: 2px solid transparent !important;
                border-radius: 0 !important;
                color: var(--av-text-sec) !important;
                font-size: 0.84rem;
                font-weight: 500;
                letter-spacing: -0.01em;
                transition: color 0.15s ease, border-color 0.15s ease;
            }}
            .stTabs [data-baseweb="tab"]:hover {{
                color: var(--av-text) !important;
            }}
            .stTabs [aria-selected="true"] {{
                color: var(--av-text) !important;
                border-bottom: 2px solid var(--av-accent) !important;
                font-weight: 600;
            }}
            .stTabs [data-baseweb="tab-highlight"] {{
                display: none !important;
            }}

            /* ============================================================
               SIDEBAR & FILTROS TÉCNICOS (ZERO PÍLULAS VERMELHAS)
               ============================================================ */
            section[data-testid="stSidebar"] {{
                background-color: var(--av-sidebar);
                border-right: 1px solid var(--av-border);
            }}
            section[data-testid="stSidebar"] .block-container {{
                padding-top: 1.25rem !important;
                padding-left: 1.15rem !important;
                padding-right: 1.15rem !important;
            }}
            .av-sidebar-brand {{
                font-family: var(--av-mono);
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                color: var(--av-text);
                padding-bottom: 0.75rem;
                border-bottom: 1px solid var(--av-border);
                margin-bottom: 1rem;
            }}
            .av-sidebar-brand span {{
                color: var(--av-accent);
            }}
            .av-sidebar-group {{
                font-family: var(--av-mono);
                font-size: 0.67rem;
                font-weight: 600;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                color: var(--av-text-muted);
                margin: 1rem 0 0.45rem 0;
            }}
            .av-sidebar-divider {{
                border: 0;
                border-top: 1px solid var(--av-border);
                margin: 1rem 0;
            }}
            .av-sidebar-meta {{
                font-family: var(--av-mono);
                font-size: 0.7rem;
                line-height: 1.65;
                color: var(--av-text-muted);
            }}
            .av-sidebar-meta strong {{
                color: var(--av-text-sec);
                font-weight: 500;
            }}

            /* Multiselect tags (Streamlit 1.69+): chips retangulares discretos em dark slate + sem corte vertical */
            span[data-tag],
            div[role="group"][aria-label="Selected values"] span[data-tag] {{
                background-color: #181E2C !important;
                background: #181E2C !important;
                border: 1px solid #2D374B !important;
                border-radius: 3px !important;
                color: #E2E8F0 !important;
                font-size: 0.72rem !important;
                font-weight: 500 !important;
                padding: 2px 6px !important;
                margin: 2px 3px 2px 0 !important;
                height: auto !important;
                line-height: 1.3 !important;
            }}
            span[data-tag] *,
            div[role="group"][aria-label="Selected values"] span[data-tag] * {{
                color: #E2E8F0 !important;
            }}
            div[role="group"][aria-label="Selected values"],
            div[data-testid="stMultiSelect"] > div > div,
            div[data-testid="stMultiSelect"] > div > div > div {{
                min-height: 36px !important;
                height: auto !important;
                max-height: none !important;
                overflow: visible !important;
                flex-wrap: wrap !important;
            }}

            /* Inputs, Selects e Radio mais compactos e precisos */
            [data-baseweb="select"] > div,
            [data-baseweb="input"] > div {{
                background-color: #111520 !important;
                border-color: var(--av-border-strong) !important;
                border-radius: 4px !important;
                font-size: 0.84rem !important;
            }}
            section[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p {{
                font-size: 0.78rem !important;
                font-weight: 500 !important;
                color: var(--av-text-sec) !important;
            }}
            .stRadio [role="radiogroup"] label {{
                padding: 0.18rem 0 !important;
            }}
            .stRadio [role="radiogroup"] label p {{
                font-size: 0.82rem !important;
                color: var(--av-text) !important;
            }}

            /* ============================================================
               FAIXA EDITORIAL DE KPIs (CONTAINER QUERIES RESPONSIVAS)
               ============================================================ */
            .av-kpi-wrap {{
                container-type: inline-size;
                margin-bottom: 1.25rem;
            }}
            .av-kpi-strip {{
                display: grid;
                grid-template-columns: repeat(var(--kpi-cols, 4), minmax(0, 1fr));
                border-top: 1px solid var(--av-border);
                border-bottom: 1px solid var(--av-border);
                background-color: rgba(17, 20, 28, 0.55);
            }}
            .av-kpi-cell {{
                padding: 0.95rem 1.15rem;
                border-right: 1px solid var(--av-border);
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                min-width: 0;
            }}
            .av-kpi-cell:last-child {{
                border-right: none;
            }}
            .av-kpi-label {{
                font-family: var(--av-mono);
                font-size: 0.68rem;
                font-weight: 500;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--av-text-muted);
                margin-bottom: 0.45rem;
            }}
            .av-kpi-value {{
                font-family: var(--av-mono);
                font-size: 1.65rem;
                font-weight: 600;
                letter-spacing: -0.03em;
                font-variant-numeric: tabular-nums;
                color: var(--av-text);
                line-height: 1.1;
            }}
            .av-kpi-value.tone-risk {{ color: var(--av-risk-high); }}
            .av-kpi-value.tone-warn {{ color: var(--av-risk-mod); }}
            .av-kpi-value.tone-ok   {{ color: var(--av-ok); }}
            .av-kpi-sub {{
                font-size: 0.76rem;
                color: var(--av-text-sec);
                margin-top: 0.4rem;
                font-family: var(--av-mono);
                font-variant-numeric: tabular-nums;
            }}
            .av-kpi-sub.tone-risk {{ color: #FCA5A5; }}
            .av-kpi-sub.tone-warn {{ color: #FCD34D; }}
            .av-kpi-sub.tone-ok   {{ color: #6EE7B7; }}

            @container (max-width: 680px) {{
                .av-kpi-strip {{
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }}
                .av-kpi-cell {{
                    border-bottom: 1px solid var(--av-border);
                }}
                .av-kpi-cell:nth-child(2n) {{
                    border-right: none;
                }}
                .av-kpi-cell:nth-last-child(-n+2) {{
                    border-bottom: none;
                }}
            }}
            @container (max-width: 380px) {{
                .av-kpi-strip {{
                    grid-template-columns: 1fr;
                }}
                .av-kpi-cell {{
                    border-right: none;
                    border-bottom: 1px solid var(--av-border);
                }}
                .av-kpi-cell:last-child {{
                    border-bottom: none;
                }}
            }}

            /* ============================================================
               EXECUTIVE INTELLIGENCE BRIEFING (CONTAINER QUERIES)
               ============================================================ */
            .av-briefing-wrap {{
                container-type: inline-size;
                margin-bottom: 1.4rem;
            }}
            .av-briefing {{
                background-color: var(--av-surface);
                border: 1px solid var(--av-border);
                border-left: 2px solid var(--av-accent);
                border-radius: 3px;
                padding: 1rem 1.25rem;
            }}
            .av-briefing.tone-warning {{
                border-left-color: var(--av-risk-mod);
            }}
            .av-briefing.tone-danger {{
                border-left-color: var(--av-risk-high);
            }}
            .av-briefing.tone-positive {{
                border-left-color: var(--av-ok);
            }}
            .av-briefing-header {{
                font-family: var(--av-mono);
                font-size: 0.69rem;
                font-weight: 600;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                color: var(--av-text-sec);
                margin-bottom: 0.75rem;
            }}
            .av-briefing-grid {{
                display: grid;
                grid-template-columns: repeat(var(--brief-cols, 3), minmax(0, 1fr));
                gap: 1.25rem;
            }}
            .av-briefing-item {{
                border-right: 1px solid var(--av-border);
                padding-right: 1.15rem;
            }}
            .av-briefing-item:last-child {{
                border-right: none;
                padding-right: 0;
            }}
            .av-briefing-item-title {{
                font-size: 0.8rem;
                font-weight: 600;
                color: var(--av-text);
                margin-bottom: 0.25rem;
            }}
            .av-briefing-item-body {{
                font-size: 0.82rem;
                color: var(--av-text-sec);
                line-height: 1.5;
            }}
            .av-num {{
                font-family: var(--av-mono);
                font-weight: 600;
                color: var(--av-text);
                font-variant-numeric: tabular-nums;
            }}
            .av-num-risk {{
                font-family: var(--av-mono);
                font-weight: 600;
                color: #FCA5A5;
                font-variant-numeric: tabular-nums;
            }}
            .av-num-ok {{
                font-family: var(--av-mono);
                font-weight: 600;
                color: #6EE7B7;
                font-variant-numeric: tabular-nums;
            }}

            @container (max-width: 720px) {{
                .av-briefing-grid {{
                    grid-template-columns: 1fr;
                }}
                .av-briefing-item {{
                    border-right: none;
                    border-bottom: 1px solid var(--av-border);
                    padding-right: 0;
                    padding-bottom: 0.75rem;
                }}
                .av-briefing-item:last-child {{
                    border-bottom: none;
                    padding-bottom: 0;
                }}
            }}

            .av-scope-badge {{
                font-family: var(--av-mono);
                font-size: 0.68rem;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: var(--av-accent);
                background-color: rgba(59, 130, 246, 0.10);
                border: 1px solid rgba(59, 130, 246, 0.28);
                border-radius: 3px;
                padding: 0.35rem 0.55rem;
                margin-bottom: 0.85rem;
                line-height: 1.35;
            }}

            .av-fallback-badge {{
                font-family: var(--av-mono);
                font-size: 0.73rem;
                color: #FCD34D;
                background-color: rgba(245, 158, 11, 0.10);
                border: 1px solid rgba(245, 158, 11, 0.28);
                border-radius: 3px;
                padding: 0.5rem 0.75rem;
                margin-top: 0.65rem;
                line-height: 1.45;
            }}
                }}
                .av-briefing-item:last-child {{
                    border-bottom: none;
                    padding-bottom: 0;
                }}
            }}

            /* ============================================================
               CABEÇALHOS DE SEÇÃO & PAINEL DE DIAGNÓSTICO
               ============================================================ */
            .av-section-head {{
                margin: 0.35rem 0 0.9rem 0;
                padding-bottom: 0.5rem;
                border-bottom: 1px solid var(--av-border);
            }}
            .av-section-kicker {{
                font-family: var(--av-mono);
                font-size: 0.66rem;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                color: var(--av-text-muted);
            }}
            .av-section-title {{
                font-size: 1.05rem;
                font-weight: 600;
                color: var(--av-text);
                letter-spacing: -0.015em;
                margin-top: 0.15rem;
            }}
            .av-section-sub {{
                font-size: 0.82rem;
                color: var(--av-text-sec);
                margin-top: 0.2rem;
            }}

            .av-diag-panel {{
                background-color: var(--av-surface);
                border: 1px solid var(--av-border);
                border-top: 2px solid var(--av-accent);
                border-radius: 3px;
                padding: 1.15rem 1.25rem;
            }}
            .av-diag-panel.tone-ok     {{ border-top-color: var(--av-ok); }}
            .av-diag-panel.tone-warn   {{ border-top-color: var(--av-risk-mod); }}
            .av-diag-panel.tone-danger {{ border-top-color: var(--av-risk-high); }}
            .av-diag-status {{
                font-family: var(--av-mono);
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                margin-bottom: 0.35rem;
            }}
            .av-diag-status.tone-ok     {{ color: var(--av-ok); }}
            .av-diag-status.tone-warn   {{ color: var(--av-risk-mod); }}
            .av-diag-status.tone-danger {{ color: var(--av-risk-high); }}
            .av-diag-body {{
                font-size: 0.86rem;
                color: var(--av-text-sec);
                line-height: 1.55;
            }}

            .av-footnote {{
                font-family: var(--av-mono);
                font-size: 0.72rem;
                color: var(--av-text-muted);
                border-top: 1px solid var(--av-border);
                padding-top: 0.65rem;
                margin-top: 0.75rem;
            }}

            /* Acessibilidade: foco via teclado e contraste de radio buttons na sidebar */
            button:focus-visible,
            input:focus-visible,
            select:focus-visible,
            [role="tab"]:focus-visible {{
                outline: 2px solid var(--av-accent) !important;
                outline-offset: 2px !important;
            }}

            section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
                border: 1.5px solid var(--av-text-muted) !important;
            }}

            /* Tabelas nativas Streamlit (margem superior evita sobreposição da toolbar no título) */
            [data-testid="stDataFrame"] {{
                border: 1px solid var(--av-border);
                border-radius: 3px;
                margin-top: 0.75rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 3. COMPONENTES REUTILIZÁVEIS
# =============================================================================

def render_masthead(
    kicker: str,
    title: str,
    subtitle: str,
    meta_items: Sequence[tuple[str, str]],
) -> None:
    meta_html = ' <span class="av-meta-sep">/</span> '.join(
        f'<span class="av-meta-item">{html.escape(k)}: <strong>{html.escape(v)}</strong></span>'
        for k, v in meta_items
    )
    st.markdown(
        f"""
        <div class="av-masthead">
            <div>
                <div class="av-kicker">{html.escape(kicker)}</div>
                <h1 class="av-title">{html.escape(title)}</h1>
                <div class="av-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div class="av-meta-bar">{meta_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(kicker: str, title: str, subtitle: str | None = None) -> None:
    sub_html = f'<div class="av-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="av-section-head">
            <div class="av-section-kicker">{html.escape(kicker)}</div>
            <h2 class="av-section-title" style="margin:0;">{html.escape(title)}</h2>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: Sequence[dict[str, str]]) -> None:
    """Renderiza faixa horizontal editorial de KPIs com divisores verticais discretos.

    Cada item aceita: `label`, `value`, `sub` (opcional), `value_tone` (opcional:
    default/risk/warn/ok), `sub_tone` (opcional: default/risk/warn/ok).
    """
    cells = []
    for item in items:
        v_tone = f" tone-{item['value_tone']}" if item.get("value_tone") else ""
        s_tone = f" tone-{item['sub_tone']}" if item.get("sub_tone") else ""
        sub_html = f'<div class="av-kpi-sub{s_tone}">{html.escape(item["sub"])}</div>' if item.get("sub") else ""
        cells.append(
            f'<div class="av-kpi-cell">'
            f'  <div class="av-kpi-label">{html.escape(item["label"])}</div>'
            f'  <div class="av-kpi-value{v_tone}">{html.escape(item["value"])}</div>'
            f'  {sub_html}'
            f'</div>'
        )
    st.markdown(
        f'<div class="av-kpi-wrap"><div class="av-kpi-strip" style="--kpi-cols: {len(items)};">{"".join(cells)}</div></div>',
        unsafe_allow_html=True,
    )


def render_briefing(
    header: str,
    items: Sequence[tuple[str, str]],
    tone: str = "neutral",
) -> None:
    """Renderiza o Executive Intelligence Briefing integrado ao tema escuro.

    `items`: lista de `(titulo, corpo_html_seguro)` — permite destaque de números
    com `<span class="av-num">`.
    """
    tone_cls = f" tone-{tone}" if tone != "neutral" else ""
    cols = len(items)
    blocks = "".join(
        f'<div class="av-briefing-item">'
        f'  <div class="av-briefing-item-title">{html.escape(title)}</div>'
        f'  <div class="av-briefing-item-body">{body_html}</div>'
        f'</div>'
        for title, body_html in items
    )
    st.markdown(
        f"""
        <div class="av-briefing-wrap">
            <div class="av-briefing{tone_cls}">
                <div class="av-briefing-header">{html.escape(header)}</div>
                <div class="av-briefing-grid" style="--brief-cols: {cols};">{blocks}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_diagnostic_panel(status_label: str, body: str, tone: str = "ok") -> None:
    st.markdown(
        f"""
        <div class="av-diag-panel tone-{tone}">
            <div class="av-diag-status tone-{tone}">{html.escape(status_label)}</div>
            <div class="av-diag-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 4. TEMPLATE PLOTLY UNIFICADO (AVIATION DARK)
# =============================================================================

def register_plotly_template() -> None:
    """Registra e ativa o template global `aviation_dark` no Plotly."""
    tpl = go.layout.Template(
        layout=go.Layout(
            separators=",.",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"family": FONT_SANS, "size": 12, "color": COLORS["text_secondary"]},
            title={
                "font": {"family": FONT_SANS, "size": 13.5, "color": COLORS["text_primary"]},
                "x": 0.0,
                "xanchor": "left",
                "y": 0.97,
                "yanchor": "top",
                "pad": {"b": 14},
            },
            xaxis={
                "showgrid": False,
                "gridcolor": COLORS["grid"],
                "gridwidth": 1,
                "zeroline": False,
                "showline": True,
                "linecolor": COLORS["axis_line"],
                "linewidth": 1,
                "tickfont": {"family": FONT_MONO, "size": 11, "color": COLORS["text_secondary"]},
                "title_font": {"family": FONT_SANS, "size": 11, "color": COLORS["text_muted"]},
            },
            yaxis={
                "showgrid": True,
                "gridcolor": COLORS["grid"],
                "gridwidth": 1,
                "zeroline": False,
                "showline": False,
                "tickfont": {"family": FONT_MONO, "size": 11, "color": COLORS["text_secondary"]},
                "title_font": {"family": FONT_SANS, "size": 11, "color": COLORS["text_muted"]},
            },
            hoverlabel={
                "bgcolor": COLORS["bg_surface_elevated"],
                "bordercolor": COLORS["border_strong"],
                "font": {"family": FONT_MONO, "size": 11, "color": COLORS["text_primary"]},
            },
            legend={
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "font": {"family": FONT_SANS, "size": 11, "color": COLORS["text_secondary"]},
                "orientation": "h",
                "yanchor": "top",
                "y": -0.16,
                "xanchor": "left",
                "x": 0.0,
            },
            colorway=[
                COLORS["accent_primary"],
                COLORS["risk_mod"],
                COLORS["risk_high"],
                COLORS["status_ok"],
                COLORS["neutral_bar_hi"],
            ],
        )
    )
    pio.templates["aviation_dark"] = tpl
    pio.templates.default = "aviation_dark"


def style_plotly_fig(
    fig: go.Figure,
    height: int = 360,
    show_legend: bool = False,
    x_grid: bool = False,
    y_grid: bool = True,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Aplica acabamento consistente do design system em qualquer gráfico Plotly."""
    default_margin = {"t": 54, "b": 66 if show_legend else 38, "l": 16, "r": 32}
    if margin:
        default_margin.update(margin)
    fig.update_layout(
        template="aviation_dark",
        separators=",.",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        showlegend=show_legend,
        margin=default_margin,
        coloraxis_showscale=False,
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "font": {"family": FONT_SANS, "size": 11, "color": COLORS["text_secondary"]},
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    fig.update_xaxes(showgrid=x_grid, gridcolor=COLORS["grid"], automargin=True)
    fig.update_yaxes(showgrid=y_grid, gridcolor=COLORS["grid"], automargin=True)
    return fig


def render_plotly_chart(fig: go.Figure) -> None:
    """Renderiza gráfico Plotly com configuração limpa (sem logo/modebar intrusiva)."""
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={
            "displaylogo": False,
            "displayModeBar": "hover",
            "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
        },
    )
