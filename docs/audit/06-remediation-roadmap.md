# Plano de Correção Priorizado (Remediation Roadmap)

**Elaborado por:** AGENTE 06 — Auditor-Chefe e Orquestrador (consolidado a partir dos Agentes 01 a 05)  
**Regra de Execução:** Este documento consolida e prioriza todas as ações corretivas diagnosticadas na auditoria. **Nenhuma alteração estrutural ou refatoração foi executada nesta etapa** — o repositório foi preservado intacto para aprovação e execução controlada por especialidade.

---

## 1. Correções Críticas (Bloqueadores — Resolver Imediatamente)

| Prioridade | IDs Relacionados | Ação Técnica Objetiva | Arquivos-Alvo | Especialidade Responsável | Critério de Aceite |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **C1** | `DS-01`, `ARCH-01`, `QA-01` | **Reconstruir o motor de inferência do Simulador (eliminar *train-serving skew*, leakage anual e bug `NaN`):** (a) extrair `src/inference/predictor.py` compartilhado com `src/features/`; (b) gerar tabela `data/gold/latest_rolling_features.parquet` (ou perfil sazonal passado) e `voos_origem_hora` indexado por `(icao_origem, hora_partida)`; (c) exigir `voos_realizados >= 30` em `route_stats` com fallback explícito para origem e tratar `np.isnan(atraso_ols)`; (d) alterar rota default de `SBGR->SBSP` para rota comercial real (ex.: `SBGR->SBRJ`); (e) remover o rótulo `"ZERO LEAKAGE"` enquanto proxies anuais existirem. | `src/inference/predictor.py` (novo), `src/features/build_features.py`, `app/streamlit_app.py` | Data Science + Arquitetura + QA | Simular voo real `TAM SBGR->SBRJ 2025-12-18 12h` bate com predição `gold` (sem inversão Maio > Dezembro); 0 valores `NaN` mascarados em 18 rotas; rota default exibe estatísticas reais. |
| **C2** | `DS-02` | **Corrigir fórmula de Duan Smearing e comparação OLS vs Log-OLS:** substituir `np.expm1(pred_log) * duan_smearing` por `np.maximum(0.0, np.exp(pred_log) * duan_smearing - 1.0)`; avaliar OLS, OLS clipado em 0, Log-OLS e baseline constante **no mesmo target**; atualizar `metrics_summary.json`, `docs/model_card.md` e `reports/relatorio_executivo.md`. | `src/modeling/train_models.py`, `docs/model_card.md`, `reports/relatorio_executivo.md` | Data Science | Comparação justa no mesmo target com $R^2$ OOT e baseline constante reportados; viés de média do Log-OLS eliminado. |
| **C3** | `DE-01` | **Corrigir schema incompatível do Amazon Athena (`HIVE_BAD_DATA`):** alterar `ano_referencia` e `mes_referencia` para `BIGINT` em `docs/athena_setup.sql` (ou fazer cast `int32` na geração do `silver`), ajustar partição `mes` (`STRING`) e adicionar DDLs para a camada `gold`. | `docs/athena_setup.sql`, `src/ingestion/vra_ingest.py` | Engenharia de Dados | Schema PyArrow dos Parquets `silver` e `gold` 100% compatível com DDL Athena (validado por teste automatizado). |
| **C4** | `UX-01`, `UX-02`, `UX-03` | **Corrigir coerência analítica, formatação numérica e responsividade crítica da UI:** (a) alinhar escopo dos filtros da sidebar (barra inline na Aba 1 ou badge claro de escopo) e tornar KPI 4 + Briefing dinâmicos; (b) padronizar 100% PT-BR (`separators=",."` no Plotly + `fmt_pt_*` + `column_config`); (c) compensar altura do `stHeader` no `padding-top` e migrar breakpoints para **CSS Container Queries** para eliminar cortes de gráficos, gauge e eixos Y. | `app/design_system.py`, `app/streamlit_app.py` | Product Design / Frontend | Zero mistura `.` vs `,`; zero cortes em títulos/eixos/gauge em 1280px e containers estreitos com sidebar aberta; eyebrow visível. |

---

## 2. Correções de Alta Prioridade (Integridade, Segurança e Confiabilidade)

| Prioridade | IDs Relacionados | Ação Técnica Objetiva | Arquivos-Alvo | Especialidade Responsável |
| :---: | :--- | :--- | :--- | :--- |
| **A1** | `QA-02` | Tratar `realizados.empty or pd.isna(atraso_med)` na Aba 1 exibindo `"N/D"` em vez de `nan min`. | `app/streamlit_app.py` | QA / Frontend |
| **A2** | `DE-02` | Adicionar `AND partida_prevista IS NOT NULL` em `src/query_s3.py` e `docs/athena_setup.sql`, e tornar `alvo_atraso_30m_ou_cancelado` anulável (`Int8`/`pd.NA`) quando `NOT voo_cancelado` e `atraso_partida_min IS NULL`. | `src/query_s3.py`, `docs/athena_setup.sql`, `src/ingestion/vra_ingest.py` | Engenharia de Dados |
| **A3** | `DS-03`, `DS-04` | Separar splits de *early stopping*, fit de calibração e avaliação de calibração (eliminar `Val ECE = 0.00000` in-sample); remover `mes` ordinal do LightGBM enquanto houver apenas 1 ano de treino e reavaliar GLM vs LightGBM regularizado em OOT. | `src/modeling/train_models.py`, `docs/model_card.md` | Data Science |
| **A4** | `ARCH-02`, `ARCH-05`, `ARCH-11` | Substituir `joblib.load()` por formato nativo LightGBM + JSON/`skops.io` (ou verificação SHA-256); validar/parametrizar entradas SQL no DuckDB (`$1` / regex); aplicar `html.escape()` em todas as variáveis interpoladas em `unsafe_allow_html=True`. | `src/modeling/train_models.py`, `app/streamlit_app.py`, `app/design_system.py`, `src/query_s3.py`, `src/features/build_features.py`, `src/eda.py` | Arquitetura / Segurança |
| **A5** | `DE-03`, `DE-04`, `DE-07`, `DE-08` | Centralizar config AWS (`us-east-1` único, sem bucket pessoal hardcoded), corrigir bug que pula upload S3 quando `silver` local existe, suportar upload S3 em `train_models.py`/`drift.py`, adicionar `requests.Session` + retries + escrita atômica (`.tmp` → `os.replace`) na ingestão e parametrizar split temporal por datas explícitas (`--train-end`, `--val-end`). | `src/config.py` (novo), `src/ingestion/vra_ingest.py`, `src/features/build_features.py`, `src/modeling/train_models.py`, `src/monitoring/drift.py` | Engenharia de Dados |
| **A6** | `ARCH-04` | Adicionar `[build-system]` ao `pyproject.toml`, declarar `joblib` (se mantido), definir upper bounds compatíveis e versionar lockfile (`uv.lock` ou equivalente). | `pyproject.toml`, lockfile | Arquitetura |
| **A7** | `QA-03`, `DS-07` | Reconciliar a narrativa de `alta_temporada` entre Aba 1 (`OR = 1,54` bruto anual) e Aba 3 (`1.06x` GLM ajustado Jan–Ago). | `app/streamlit_app.py`, `reports/relatorio_executivo.md` | Data Science + UX |

---

## 3. Melhorias Metodológicas (Data Science & Machine Learning)

1. **Resolver multicolinearidade nos modelos explicativos (`DS-05`):** remover pares colineares (`taxa_risco_*_30d` vs `atraso_medio_*_30d`) nos modelos OLS/GLM até `VIF < 5` e reportar explicitamente os VIFs no Model Card.
2. **Substituir estimativa pontual OLS por incerteza/quantis (`DS-06`):** dado $R^2 = 2\%$ OOT e `RMSE = 33,4 min`, migrar a Frente A para Regressão Quantílica (P50 / P90) ou modelo em dois estágios (*hurdle*/Tweedie), exibindo faixa de incerteza ao usuário.
3. **Qualidade e cobertura das features (`DS-08`, `DS-09`, `DS-10`, `DS-11`):**
   - Ingerir `2024-12` como *warm-up* para eliminar o *cold start* da janela de 30 dias em Janeiro e estimar priors bayesianos estritamente sobre `train`.
   - Calcular `voos_origem_hora` sobre **todos** os voos da Silver (`N+I+G+C`) antes do filtro doméstico (recuperando 32,5% do tráfego de SBGR e 28,8% de SBGL).
   - Padronizar saneamento de outliers extremos `[-120, 1440]` na camada Silver antes de gerar `alvo_risco` e estatísticas da EDA; tratar `numero_assentos == 0` (2.712 voos) e documentar o descarte de `15.522` voos com `partida_prevista IS NULL`.
4. **Métricas operacionais de decisão (`DS-12`, `DS-13`, `DS-14`):** incluir matriz de confusão, Precision/Recall/F1 e Lift por decil no Model Card; ajustar `CategoricalDtype` somente no `train`; ativar `deterministic=True, force_col_wise=True` no LightGBM.
5. **Evolução preditiva (médio/longo prazo):** ingerir histórico multi-ano (2023–2025) para capturar sazonalidade de Dezembro no treino e avaliar integração de dados meteorológicos (METAR/TAF).

---

## 4. Melhorias Arquiteturais

1. **Camada de Storage unificada Local/S3 (`ARCH-03`, `DE-06`):** criar `src/storage/repository.py` controlado por `DATA_BACKEND=local|s3`, alinhando o funcionamento real do dashboard à arquitetura documentada e permitindo deploy limpo em containers/Streamlit Cloud.
2. **Configuração centralizada e paths independentes do CWD (`ARCH-07`, `ARCH-10`, `ARCH-12`):** criar `src/config.py` com suporte a variáveis de ambiente e `.env.example`, removendo `sys.path.insert` e paths relativos ao CWD.
3. **Confiabilidade e observabilidade (`ARCH-09`, `ARCH-13`, `QA-06`, `DE-12`):** envolver conexões DuckDB em `with duckdb.connect() as con:`, adicionar `try/except` amigável no carregamento do Streamlit, substituir `.iloc[0]` fixo do mês 12 por seleção dinâmica, mover `logging.basicConfig()` para entrypoints e substituir `print()` em `src/eda.py`.
4. **Modularização do frontend (`ARCH-15`):** quebrar `app/streamlit_app.py` (1.146 linhas) em `app/views/{executive,simulator,drivers,drift}.py`.
5. **Orquestração do pipeline (`ARCH-16`, `DE-15`):** criar entrypoint único `python -m src.pipeline` (ou `Makefile`) encadeando as 6 etapas com validação de saída.

---

## 5. Melhorias de Performance

1. **Eliminar cópia de 790k linhas por rerun no Streamlit (`ARCH-06`, `DE-06`):** substituir `pd.read_parquet("predictions_2025.parquet")` + `preds.copy()` (~245 MB RAM/sessão) por consultas agregadas via DuckDB sob demanda ou cubos `gold` pré-agregados leves (<10 MB RAM); isolar o Simulador com `@st.fragment` e cachear `holidays.Brazil()`.
2. **Otimizar armazenamento Parquet na camada `gold` (`DE-09`, `DE-14`):** converter colunas de predição/probabilidade para `float32`, usar compressão `ZSTD` + `row_group_size=100_000` (redução estimada >55% em `predictions_2025.parquet`) e salvar `data_partida` como `date32`.
3. **Streaming DuckDB no feature engineering (`DE-05`, `build_features.py`):** reduzir materialização dupla em Pandas (`.df()` + `.copy()`) usando `COPY (...) TO '...' (FORMAT PARQUET, COMPRESSION ZSTD)` quando viável; reutilizar um único `boto3.client` com `Config(retries/timeouts)` e executar `LOAD` antes de `INSTALL` nas extensões DuckDB.

---

## 6. Melhorias Visuais e de UX/Acessibilidade

1. **Acessibilidade WCAG 2.1 AA e Daltonismo (`UX-04`, `UX-08`, `UX-13`):** elevar `text_muted` para `#8494A7` (contraste `>= 5,8:1`), piso tipográfico `0.72rem`, reforçar contraste dos *radio buttons* na sidebar, adotar paleta segura para daltonismo com consistência entre `fig_or` e `fig_ols`, adicionar `:focus-visible` e usar `<h2>` em `render_section_header`.
2. **Rigor em Data Visualization (`UX-05`, `UX-06`, `UX-07`, `UX-09`, `UX-11`, `QA-04`):**
   - Converter `fig_or` (escala log centrada em `1.0`) e `fig_ols` para **Forest Plots** com barras de erro IC 95% visíveis; mapear labels humanos no `fig_imp`.
   - Unificar uma única régua semântica de risco em `design_system.py`.
   - Tornar range do Gauge dinâmico, rotular `"Média BR: 9,02%"` e sinalizar rotas com fallback.
   - Corrigir `vrect` do Teste OOT para `2025-11..2025-12` (eliminando tick fantasma `"Jan 2026"`), adicionar `rangemode="tozero"` e `hovermode="x unified"` em `fig_cal`, reposicionar anotações do PSI e dar espaçamento acima do `st.dataframe`.
3. **Polimento e consistência (`UX-10`, `UX-12`, `UX-14`, `QA-07`):** unificar tokens entre `.streamlit/config.toml` e `design_system.py`, padronizar `height=380` em gráficos pareados, remover `@import` duplicado de Google Fonts, encapsular `render_plotly_chart()` com `displaylogo: False` e `modebar` não intrusiva, e exibir `st.info` quando filtros restritos zerarem `emp_viz`/`orig_viz`.

---

## 7. Melhorias Incrementais (Qualidade Contínua e Higiene)

1. **Migrar depreciações do Streamlit (`QA-05`):** substituir as 11 chamadas `use_container_width=True` por `width="stretch"`.
2. **Expandir cobertura de testes automatizados (`QA-09`, `DE-15`):** adicionar `pytest-cov` em `dev`, incorporar testes com `AppTest`, testes de *edge cases* do simulador, testes de não-leakage temporal e testes de contrato de schema Parquet ↔ Athena (meta: ≥ 70% em `src/`).
3. **Zerar apontamentos de linting (`QA-10`):** corrigir os 53 alertas do `ruff check` (incluindo `F401`, `F541`, `ISC004`, `UP035`/`UP037`) e ativar CI (GitHub Actions).
4. **Integridade fina e higiene do repositório (`DE-10`, `DE-13`, `ARCH-15`, `QA-11`):** derivar `ano`/`mes` de `partida_prevista`, deduplicar na camada `silver`, logar alertas de conversão `NaT` em `vra_ingest.py`, remover `.gitkeep` redundantes e decidir sobre o diretório `notebooks/` vazio.
