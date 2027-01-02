# Relatório Executivo — Auditoria Multiagente (Aviation Intelligence / ANAC 2025)

**Orquestrador:** AGENTE 06 — Auditor-Chefe e Orquestrador  
**Equipe de Auditoria:**
- **Agente 01:** Arquiteto de Software e System Design ([01-system-design-audit.md](./01-system-design-audit.md))
- **Agente 02:** Cientista de Dados e Machine Learning ([02-data-science-ml-audit.md](./02-data-science-ml-audit.md))
- **Agente 03:** Engenheiro de Dados e AWS ([03-data-engineering-aws-audit.md](./03-data-engineering-aws-audit.md))
- **Agente 04:** QA Engineer e Auditor Funcional ([04-qa-functional-audit.md](./04-qa-functional-audit.md))
- **Agente 05:** Product Designer e Auditor Visual — código + inspeção ao vivo no navegador ([05-visual-ux-audit.md](./05-visual-ux-audit.md))

**Escopo:** Auditoria técnica profunda, *read-only* (preservando o estado atual do repositório), com execução de testes automatizados, recomputações estatísticas sobre os Parquets/modelos reais e renderização ao vivo do dashboard Streamlit.

---

## 1. Estado Geral do Projeto e Notas Fundamentadas (0 a 10)

O projeto **Aviation Intelligence / ANAC 2025** possui uma **proposta de valor excelente, arquitetura Medallion conceitualmente madura e direção visual acima da média de protótipos Streamlit**. Entretanto, a auditoria multiagente comprovou que, no estado atual, o projeto encontra-se em estágio de **protótipo analítico avançado com defeitos críticos que impedem uso operacional ou decisório confiável** — especialmente no Simulador de Risco, na validade científica de parte das comparações/calibrações de ML, no DDL do Amazon Athena e na responsividade/consistência do dashboard.

| Dimensão Auditada | Nota (0–10) | Diagnóstico Sintético Baseado em Evidências |
| :--- | :---: | :--- |
| **1. Arquitetura & System Design** | **5,4 / 10** | Boa estrutura Medallion em `src/`, mas `streamlit_app.py` (1.146 linhas) acopla UI, agregações pesadas (`preds.copy()` de 790k linhas) e lógica duplicada de inferência; falta lockfile, env vars e segurança em `joblib.load()`/SQL DuckDB. |
| **2. Confiabilidade dos Dados** | **6,5 / 10** | Base oficial ANAC íntegra (`789.695` voos, 0 perda `raw -> silver`, janela 30d sem *same-day leakage*); penalizada por 15.522 voos descartados silenciosamente, 2.712 voos com `0` assentos, 385 outliers extremos (até `+44.635 min`), `-32,5%` de tráfego ausente no congestionamento de SBGR e *cold start* em Jan/2025. |
| **3. Confiabilidade Científica do Modelo** | **4,5 / 10** | Split temporal e HC3 bem intencionados, porém comprometidos por: simulador com *train-serving skew* e sazonalidade invertida (`DS-01`), comparação injusta OLS vs Log-OLS + bug matemático no Duan Smearing (`DS-02`), calibração isotônica avaliada in-sample (`Val ECE = 0.00000`, `DS-03`), `mes` no LightGBM causando colapso em Dez (`AUC = 0,5568`, inferior ao GLM `0,6447`, `DS-04`), `VIF = 16,77` (`DS-05`) e OLS com $R^2 = 2\%$ pior que média constante (`DS-06`). |
| **4. Infraestrutura & Pipeline de Dados (AWS/DuckDB)** | **6,8 / 10** | Excelente compressão `raw -> silver` (12,55x) e plano físico otimizado do DuckDB (1 scan em 1,77 s); penalizada por DDL Athena incompatível (`INT` vs `INT64`, `DE-01`), divergência de métricas `query_s3`/Athena vs `gold` (`-2,30 p.p.` na `ACN`, `DE-02`), regiões AWS conflitantes (`us-east-2` vs `us-east-1`), skip silencioso de upload S3 e `predictions_2025.parquet` inflado em `float64`. |
| **5. Qualidade Funcional & QA** | **5,8 / 10** | App inicia sem crash e 4 testes existentes passam; penalizada por defeito crítico no estado default do Simulador (`SBGR->SBSP` gerando `NaN` mascarado como `0.0m`, `QA-01`), exibição literal de `nan min` na Aba 1 (`QA-02`), contradição `OR = 1,54` vs `1.06x`, 11 warnings `use_container_width`/rerun, 53 erros no `ruff` e cobertura de testes de apenas **~9,1%**. |
| **6. Qualidade Visual & UX** | **6,2 / 10** | Estética dark obsidian sofisticada (`Inter` + `JetBrains Mono`); penalizada por desconexão dos filtros da sidebar (`UX-01`), mistura PT-BR/EN-US no mesmo KPI (`UX-02`), cortes severos em gráficos/gauge/eyebrow confirmados ao vivo quando a sidebar está expandida (`UX-03`), `text_muted` abaixo de WCAG AA (`3,87:1`), Odds Ratios sem escala log/IC 95% e 4 réguas de cor conflitantes. |
| **Média Geral Ponderada** | **5,9 / 10** | **Protótipo promissor e visualmente ambicioso, porém NÃO pronto para uso decisório/produção sem executar as correções P0/P1.** |

---

## 2. Resultado da Validação Cruzada (Fase 03)

O cruzamento independente dos 5 relatórios especialistas + inspeção ao vivo no navegador revelou **convergências críticas** e corrigiu **1 falso positivo**:

1. **Convergência Quádrupla no Simulador de Risco (Defeito Sistêmico #1):**
   - **Browser Ao Vivo:** detectou visualmente `Atraso Esperado: 0.0m` e `Rota SBGR->SBSP: 100.0%` na tela inicial.
   - **Agente 04 (QA):** provou que `SBGR->SBSP` tem **1 único voo** sem atraso registrado (`NaN`), fazendo `max(0.0, float('nan'))` mascarar `NaN` como `0.0m` (afetando 18 rotas).
   - **Agente 02 (DS/ML):** provou que o simulador injeta médias anuais de todo 2025 (leakage futuro) no lugar da janela móvel de 30 dias, congela `voos_origem_hora` e **inverte a sazonalidade** (prevendo `17,61%` em Maio vs `10,70%` no pico real de Dezembro).
   - **Agente 01 (Arquitetura):** identificou a causa raiz — duplicação da lógica de inferência dentro de `app/streamlit_app.py` sem uma *online feature store* de 30 dias.
2. **Resolução de Contradição sobre `docs/athena_setup.sql` (Falso Positivo Eliminado):**
   - O Agente 01 suspeitou de *schema drift* na coluna `justificativa` (Athena) vs `codigo_justificativa` (`vra_ingest.py`).
   - A verificação direta do Auditor-Chefe no schema físico PyArrow de `data/silver/ano=2025/mes=01/vra_2025_01.parquet` confirmou que a coluna física **é** `justificativa: large_string` (removendo o falso positivo). O defeito real que quebra o Athena está nos tipos `ano_referencia`/`mes_referencia` (`INT` no DDL vs `int64` no Parquet), comprovado pelo Agente 03 (`DE-01`).
3. **Risco Latente no Gauge `[0, 35%]`:**
   - O Agente 05 (UX) apontou risco de truncamento acima de `35%`; o Agente 04 (QA) observou máximo de `21,73%` no simulador atual. Cruzando com o Agente 02 (DS), as probabilidades reais calibradas em `test` chegam a **`68,29%`** — logo, o truncamento do gauge é um **risco latente real** que se manifestará assim que o *train-serving skew* (`DS-01`) for corrigido.
4. **Causa Raiz da Truncagem Visual Ao Vivo:**
   - Os cortes de títulos, eixos Y e gauge observados ao vivo pelo navegador foram explicados pelo Agente 05 no CSS: `@media (max-width: 900px)` avalia o viewport total e ignora os `300px` ocupados pela sidebar expandida.
5. **Confirmação Múltipla de Inconsistências de Governança:**
   - Três agentes independentes (DS, QA, UX) confirmaram que `fig_cal` sombreia Outubro (`val`) como `"Teste OOT"`; cinco agentes confirmaram valores hardcoded (`0.7130`, `789.695`, `9.02%`) e divergência entre S3 anunciado vs execução 100% local.

---

## 3. Principais Riscos (Severidade Crítica e Alta)

| # | Risco Consolidado | Severidade | IDs | Impacto no Negócio / Confiabilidade |
| :---: | :--- | :---: | :--- | :--- |
| **1** | Simulador com *train-serving skew*, leakage anual, sazonalidade invertida e rota default `SBGR->SBSP` mascarando `NaN` como `0.0m` | **CRÍTICA** | `DS-01`, `ARCH-01`, `QA-01` | Decisões operacionais erradas (subestima Dezembro pela metade) e erro visível logo na primeira tela do Simulador. |
| **2** | Comparação inválida OLS vs Log-OLS (targets distintos) + erro matemático no Duan Smearing | **CRÍTICA** | `DS-02` | Conclusão científica falsa no Model Card e no Relatório Executivo sobre melhoria do Log-OLS. |
| **3** | DDL do Amazon Athena incompatível (`INT` vs `INT64`) + divergência de métricas `query_s3`/Athena vs `gold` (`-2,30 p.p.` na `ACN`) | **CRÍTICA / ALTA** | `DE-01`, `DE-02` | Quebra imediata (`HIVE_BAD_DATA`) em consultas Athena e números oficiais divergentes entre camadas. |
| **4** | Desconexão de filtros da sidebar, mistura PT-BR/EN-US e cortes severos de layout com sidebar expandida | **CRÍTICA** | `UX-01`, `UX-02`, `UX-03` | Leitura cruzada enganosa de KPIs filtrados vs estáticos e gráficos ilegíveis em resoluções corporativas (1280px). |
| **5** | Calibração isotônica avaliada in-sample (`Val ECE = 0.00000`), overfitting do LightGBM em Dezembro (`AUC = 0,5568`, inferior ao GLM) e `VIF = 16,77` | **ALTA** | `DS-03`, `DS-04`, `DS-05`, `DS-06` | Superestimação da qualidade preditiva e baixa confiabilidade dos coeficientes explicativos e do OLS ($R^2 = 2\%$). |
| **6** | Deserialização `joblib.load()` sem integridade, SQL f-string no DuckDB, ausência de lockfile e arquitetura 100% local (quebra em clone limpo) | **ALTA** | `ARCH-02`..`06`, `DE-06` | Riscos de segurança (RCE/SQLi), falhas de reprodutibilidade e OOM sob múltiplos usuários (~245 MB/sessão). |
| **7** | Exibição literal de `nan min` na Aba 1, contradição `OR = 1,54` vs `1.06x` e cobertura de testes de ~9,1% | **ALTA** | `QA-02`, `QA-03`, `QA-09` | Perda de credibilidade executiva e alta probabilidade de regressões silenciosas. |

---

## 4. Pontos Fortes do Projeto

- **Domínio e transparência analítica:** escolha relevante de problema real (ANAC VRA 2025, 789.695 voos), inclusão de monitoramento mensal de PSI e reconhecimento honesto do choque de Dezembro no `model_card.md`.
- **Engenharia de janelas no DuckDB:** uso correto de `RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING` sem *same-day leakage*, executando 1 único scan Parquet em `1,77 s` com compressão `12,55x` na camada Silver.
- **Segurança de credenciais:** zero credenciais/chaves AWS expostas no código ou Git, uso de `PROVIDER credential_chain` no DuckDB e `.gitignore` adequado.
- **Identidade visual ambiciosa:** design system dark obsidian coerente (`Inter` + `JetBrains Mono`), narrativa executiva bem estruturada e sanitização de HTML (`html.escape`) na maior parte dos componentes.

---

## 5. Prioridades Imediatas de Melhoria

Consulte o plano detalhado passo a passo em **[06-remediation-roadmap.md](./06-remediation-roadmap.md)**. Em resumo, a ordem recomendada de execução é:
1. **Sprint de Estabilização (Críticos — C1 a C4):** corrigir o motor do Simulador (`predictor.py` + `latest_rolling_features` + rota default + tratamento de `NaN`), corrigir Duan Smearing e comparação justa da Frente A, corrigir `athena_setup.sql`, e corrigir escopo de filtros + formatação PT-BR + Container Queries no dashboard.
2. **Sprint de Confiabilidade & ML (Altos — A1 a A7):** corrigir `nan min` na Aba 1, alinhar filtro `partida_prevista IS NOT NULL` em S3/Athena, separar split de calibração + remover `mes` do LightGBM, endurecer segurança (`joblib`/SQL/HTML), unificar config AWS/S3 e adicionar lockfile.
3. **Sprint de Escala & Qualidade Contínua:** migrar consumo do Streamlit para DuckDB/pré-agregados (`float32` + `ZSTD`), resolver `VIF < 5` nos modelos explicativos, adotar Forest Plots com IC 95% e acessibilidade WCAG AA, migrar `use_container_width` e elevar cobertura de testes para ≥ 70% em `src/`.
