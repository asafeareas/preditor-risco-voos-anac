# Auditoria Visual, UI/UX e Data Visualization

**Agente:** AGENTE 05 — Product Designer e Auditor Visual  
**Escopo Auditado:**
1. **Inspeção estática de Design System e código UI:** `.streamlit/config.toml`, `app/design_system.py` (732 linhas) e `app/streamlit_app.py` (1.146 linhas).
2. **Inspeção visual ao vivo no navegador (`http://localhost:8501`):** execução real do dashboard Streamlit cobrindo Sidebar, Masthead e todas as 4 abas (`Visão Executiva & Insights`, `Simulador de Risco`, `Drivers Estatísticos`, `Saúde do Modelo & Drift (PSI)`), incluindo interação com o Simulador de Risco.

**Referências de qualidade visual:** Linear (`linear.app`), Vercel (`vercel.com`) e Bloomberg Terminal.

---

## 1. Sumário Executivo e Nota Final

### **Nota Final de Qualidade Visual e UX: `6,2 / 10`**

*(Nota base de código/design system `6,4` ajustada para `6,2` após a inspeção ao vivo no navegador confirmar defeitos concretos de renderização: eyebrow do cabeçalho oculto atrás da barra fixa `stHeader`, truncamento severo de gráficos/eixos/gauge em containers estreitos quando a sidebar está expandida, modebar do Plotly sobrepondo títulos e toolbar da tabela sobrepondo o subtítulo na Aba 4.)*

| Dimensão Avaliada | Peso | Nota | Síntese com Evidências |
| :--- | ---: | ---: | :--- |
| 1. Design System, Estética & Tokens | 20% | **7,5** | Direção de arte dark obsidian madura (`Inter` + `JetBrains Mono`, `tabular-nums`, hairlines de `1px`), acima da média de apps Streamlit; penalizada por contraste falho em `text_muted` e dessincronia `config.toml` × `design_system.py`. |
| 2. UX, Navegação & Coerência Funcional | 25% | **5,8** | Sidebar global inerte em 3 de 4 abas, KPI/Briefing estáticos sob filtro na Aba 1, eyebrow oculto atrás do `stHeader` no carregamento ao vivo e contradição de período OOT (`NOV–DEZ` vs `2025-10..12`). |
| 3. Data Visualization & Rigor Estatístico | 25% | **6,0** | Mistura PT-BR/EN-US no mesmo KPI, Odds Ratios em barras lineares a partir do zero sem IC 95%, 4 escalas de risco divergentes, anotação `"Média anual 9,02%"` sobrepondo barras Jan–Abr e tick fantasma `"Jan 2026"` na calibração. |
| 4. Engenharia CSS & Responsividade (Código + Ao Vivo) | 15% | **5,5** | Confirmado ao vivo: com sidebar expandida (`300px`), o breakpoint `@media (max-width: 900px)` não dispara sobre a largura útil do container principal, comprimindo gráficos lado a lado em `~208px` (cortando títulos, eixos Y, barras e gauge). |
| 5. Acessibilidade (WCAG & Daltonismo) | 15% | **5,5** | `text_muted` (`#64748B`) falha WCAG 2.1 AA (`3,87:1`–`4,14:1`) em microtipografia (`10–11px`), radio buttons não selecionados quase invisíveis na sidebar, vermelho/verde sem redundância e falta de `:focus-visible` / `<h2>`. |
| **Total Ponderado** | **100%** | **6,2** | **Forte identidade estética; requer correções de responsividade real, coerência funcional, rigor visual estatístico e acessibilidade.** |

---

## 2. Evidências da Inspeção Visual ao Vivo (`http://localhost:8501`)

Na renderização ao vivo da aplicação (com sidebar expandida ocupando `300 px` e área útil do painel principal em `~562 px` / `tabpanel = 480 px`), foram observados diretamente os seguintes comportamentos:

1. **Header & Sidebar:**
   - O eyebrow `"AVIATION INTELLIGENCE // ANAC VRA 2025"` (posicionado em `y = 40 px`) fica **oculto atrás da barra fixa superior do Streamlit (`stHeader`, `60 px`)**.
   - A barra de abas sofre truncamento horizontal, escondendo a 4ª aba atrás de scroll horizontal `>` (e ao ativar a 4ª aba, a seta `<` sobrepõe `"Simulador de Risco"`).
   - Os círculos dos *radio buttons* não selecionados em `02 · SAZONALIDADE` têm contraste muito baixo contra o fundo escuro da sidebar.
2. **Aba 1 (`Visão Executiva & Insights`):**
   - Todos os 4 títulos dos gráficos Plotly são cortados à direita em layout de 2 colunas (`~208 px`–`243 px` por gráfico), além de rótulos do eixo Y cortados à esquerda (`"ul Conecta (ACN)"`, `"irão Preto (SBRP)"`) e valores de barras cortados à direita.
   - A anotação `"Média anual 9,02%"` sobrepõe diretamente os rótulos numéricos e topos das barras de Jan–Abr.
3. **Aba 2 (`Simulador de Risco`):**
   - O título do Gauge é cortado nas duas extremidades (`"BABILIDADE CALIBRADA DE RI"`) e o valor central (`"10.7%"`) fica parcialmente cortado pelo arco em largura reduzida (`~172 px`).
   - Labels de 1 linha vs 2 linhas desalinham verticalmente os selects na grade 3×2; valores dos dropdowns são truncados (`"Congonhas (S"`, `"Guarulhos (SI"`).
   - No estado inicial, o card exibe `Atraso Esperado: 0.0m` com parêntese órfão `")"` em nova linha e `Rota SBGR->SBSP: 100.0%` (validado na Fase 03 como consequência direta de `QA-01`).
   - **Interação validada ao vivo:** alterar para `GOL (GLO)`, `SBSP -> SBCF`, `6h` atualizou corretamente probabilidades (`10.7%` → `6.4%`), diagnóstico (`BAIXO RISCO OPERACIONAL`) e sinais históricos sem travamentos; ao escolher origem igual ao destino, o app ajustou automaticamente o destino.
4. **Aba 3 (`Drivers Estatísticos`):**
   - Nos dois gráficos superiores (GLM e OLS), os rótulos do eixo Y perdem quase todo o prefixo à esquerda e os valores negativos do OLS (`-1.49m`, `-2.30m`, `-4.37m`) colidem com o texto do eixo Y.
   - A barra de ferramentas do Plotly (*modebar*) sobrepõe o título do gráfico OLS.
   - No gráfico inferior (LightGBM), a barra superior tem o último dígito cortado (`"32.61"` em vez de `"32.617"`).
5. **Aba 4 (`Saúde do Modelo & Drift (PSI)`):**
   - Títulos dos gráficos de Calibração e PSI cortados; *modebar* sobrepõe o título do PSI; rótulos `"Crítico (0.25)"` e `"Atenção (0.10)"` cruzam barras; eixo X da Calibração exibe tick fantasma `"Jan 2026"`.
   - Na tabela `Monthly Telemetry Ledger`, a toolbar flutuante do `st.dataframe` sobrepõe o título `"Tabela Consolidada de Desempenho e Estabilidade (2025)"`, e a coluna `Gap (p.p.)` fica cortada horizontalmente.

---

## 3. Catálogo Consolidado de Problemas Visuais e de UX

| ID | Severidade | Arquivo / Componente | Evidência (Código + Inspeção Ao Vivo) | Recomendação |
| :--- | :--- | :--- | :--- | :--- |
| **UX-01** | **CRÍTICA** | `app/streamlit_app.py` (L313–385, L432, L457–492, L549–558, L704–1166) | Sidebar de filtros é inerte nas Abas 2–4 sem aviso; na Aba 1, o 4º KPI (`17.99%`) e todo o Briefing são estáticos; anotação `x="Mai"` sobrepõe barras Jan–Abr e fica órfã em Alta Temporada | Tornar KPI 4 e Briefing dinâmicos sobre `df_filt`, ancorar anotação em `xref="paper"` (acima das barras) e mover filtros para barra inline da Aba 1 ou exibir badge explícito de escopo |
| **UX-02** | **CRÍTICA** | `app/streamlit_app.py` (todo o arquivo) | Mistura generalizada PT-BR vs EN-US, inclusive na mesma linha (`9.02%` + `+0.00 p.p. vs média anual (9,02%)`; `789.695` + `12.3 min`; tabela Aba 4 sem formatação padronizada) | Centralizar `fmt_pt_num`/`fmt_pt_pct`/`fmt_pt_int` em `design_system.py`, definir `separators=",."` no template Plotly e usar `st.column_config.NumberColumn` na tabela |
| **UX-03** | **CRÍTICA** | `app/design_system.py` (L76–94, L329–336, L412–425), `app/streamlit_app.py` | **Confirmado ao vivo:** `@media (max-width: 900px)` avalia viewport e ignora `300px` da sidebar, impedindo empilhamento em containers estreitos e causando cortes severos em títulos, eixos Y, barras, gauge e inputs; além disso, eyebrow do masthead fica oculto atrás do `stHeader` (`60px`) | Aumentar `padding-top` do `.block-container` para compensar `stHeader`, adotar **CSS Container Queries** (`container-type: inline-size`), reduzir padding lateral em `<1280px` e remover seletores frágeis (`> > >`, `aria-label` em inglês) |
| **UX-04** | **ALTA** | `app/design_system.py` (L29, L149, L221, L234, L309, L439, L662) | `text_muted = "#64748B"` falha WCAG 2.1 AA (`3,87:1`–`4,14:1`, abaixo de `4,5:1`) em fontes micro (`10,6–11,2px`); radio buttons não selecionados na sidebar quase invisíveis ao vivo | Elevar `text_muted` para `#8494A7` (`>= 5,8:1`), definir piso tipográfico de `0.72rem` (`11,5–12px`) e reforçar borda dos radio buttons não selecionados |
| **UX-05** | **ALTA** | `app/streamlit_app.py` (L866–967) | Odds Ratios plotados em barras lineares saindo de `0` (distorcendo `0.5x` vs `2.0x`), sem IC 95% visível, misturando variável contínua com dummies e exibindo nomes técnicos crus no LightGBM | Converter `fig_or` e `fig_ols` para **Forest Plots** com `error_x` (IC 95%) e eixo X logarítmico (`type="log"`) em `fig_or`; mapear nomes legíveis no `fig_imp` |
| **UX-06** | **ALTA** | `app/streamlit_app.py` (L446, L622, L671, L765–773) | Quatro réguas semânticas de cor divergentes para a mesma métrica (`Taxa de Risco %`): `12,5%` aparece vermelho em KPIs/Aeroportos, mas âmbar em Operadoras e Simulador | Centralizar uma única régua semântica de risco em `design_system.py` e documentá-la na legenda |
| **UX-07** | **ALTA** | `app/streamlit_app.py` (L735–742, L770–801, L817) | Gauge fixado em `[0, 35]` (risco latente de saturação após correção `DS-01` + corte visual confirmado ao vivo), threshold `9.02` sem rótulo e fallback silencioso para rotas sem histórico | Tornar range do gauge dinâmico (`max(35, ceil(pct/5)*5+5)`), rotular `"Média BR: 9,02%"` e exibir badge/aviso quando rota usar fallback |
| **UX-08** | **ALTA** | `app/streamlit_app.py` (L870, L908, L1097–1102) | Paleta vermelho/verde sem redundância para daltonismo em `fig_or` e `fig_psi`, além de troca inconsistente para âmbar/azul no gráfico irmão `fig_ols` | Adotar paleta consistente e segura para daltonismo (ex.: azul/neutro vs âmbar/vermelho-laranja) com rótulos de valor/status |
| **UX-09** | **MÉDIA** | `app/streamlit_app.py` (L402 vs L1056–1064) | Masthead declara `SPLIT OOT: NOV–DEZ`, mas `fig_cal` sombreia a partir de `2025-10` (Outubro=`val`) e exibe tick fantasma `"Jan 2026"` no eixo X | Ajustar `x0="2025-11"` e fixar eixo X categórico/range até `2025-12` |
| **UX-10** | **MÉDIA** | `.streamlit/config.toml` vs `app/design_system.py` | Dessincronia de tokens (`#E6EAF2` vs `#F1F5F9`, `#232836` vs `#1E2433`), cores hardcoded no CSS e token morto `accent_cyan` | Unificar tokens entre `config.toml` e `COLORS`, remover tokens mortos |
| **UX-11** | **MÉDIA** | `app/streamlit_app.py` (L1055–1128) | Anotações `0.10`/`0.25` no PSI colidem com barras (confirmado ao vivo), `fig_cal` sem `rangemode="tozero"` e sem `hovermode="x unified"`, e toolbar do `st.dataframe` sobrepõe título da tabela | Reposicionar anotações do PSI à direita com `bgcolor`, adicionar `rangemode="tozero"`, `hovermode="x unified"` e margem superior antes do `st.dataframe` |
| **UX-12** | **MÉDIA** | `app/streamlit_app.py` (L559 vs L603, L1090 vs L1127) | Alturas desalinhadas em gráficos pareados (`380` vs `360` na Aba 1; `360` vs `380` na Aba 4) e Aba 1 sem `render_section_header` | Padronizar `height=380` em todos os pares e alinhar cabeçalhos entre abas |
| **UX-13** | **MÉDIA** | `app/design_system.py` (L164–189, L522–527), `app/streamlit_app.py` | Sem `:focus-visible` customizado, `render_section_header` usa `<div>` em vez de `<h2>`, e tabela Aba 4 sem `column_config`/destaque visual de status | Adicionar `:focus-visible`, usar `<h2>` semântico e configurar `column_config` na tabela |
| **UX-14** | **BAIXA** | `.streamlit/config.toml` + `app/design_system.py:55`, `app/streamlit_app.py` | Google Fonts carregadas duas vezes (`config.toml` + `@import` CSS por rerun); *modebar* padrão do Plotly visível e sobrepondo títulos (confirmado ao vivo) | Remover `@import` duplicado no CSS e criar helper `render_plotly_chart()` com `config={"displaylogo": False, "displayModeBar": "hover"}` ou oculta |

---

## 4. Avaliação de Consistência Visual (Benchmark: Linear / Vercel / Bloomberg)

- **Onde o projeto se aproxima dos benchmarks:** paleta dark obsidian elegante, tipografia `Inter` + `JetBrains Mono` com alinhamento tabular, uso de divisórias finas (`1px`) em vez de cards pesados, painéis de síntese executiva bem estruturados e feedback interativo imediato no Simulador.
- **Onde o projeto se distancia dos benchmarks:** falta de **precisão editorial e sistêmica** (mistura de vírgula e ponto no mesmo KPI, 4 escalas de cor conflitantes, gráficos cortando títulos/eixos quando a sidebar está aberta, modebar sobrepondo texto, e controles da sidebar desconectados de 3 das 4 abas). Resolver `UX-01` a `UX-06` elevará imediatamente a percepção de qualidade para padrão de produto profissional.
