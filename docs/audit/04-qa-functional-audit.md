# Auditoria Funcional e de QA — Aviation Intelligence / ANAC 2025

**Agente:** AGENTE 04 — QA Engineer e Auditor Funcional  
**Ambiente verificado:** Python `3.12.10` (`.venv`), Streamlit `1.69.0`, Pandas `3.1.2`, NumPy `2.6.0`, Plotly `7.3.0`, LightGBM `4.7.0`, Scikit-Learn `1.10.0`, Statsmodels `0.15.0`, DuckDB `2.0.1`, Pytest `9.2.0`, Ruff.  
**Método:** Execução prática de `pytest`, `ruff check`, medição de cobertura via `trace`, e suíte funcional de 39 cenários via `streamlit.testing.v1.AppTest` + chamadas diretas de *edge cases* e testes de resiliência (em diretório temporário fora do repositório, sem alterar nenhum arquivo do projeto).

---

## 1. Resumo Executivo e Nota Final

### **Nota de Qualidade Funcional e QA: `5,8 / 10`**

A aplicação Streamlit inicializa sem exceções, carrega os artefatos locais e não sofre *crashes* em filtros vazios ou restritos; os 4 testes unitários existentes passam. Contudo, a validação prática revelou **1 defeito CRÍTICO** (o estado inicial/default do Simulador seleciona a rota anômala `SBGR -> SBSP` com apenas 1 voo e `atraso_ols = NaN` silenciosamente mascarado como `0.0m`), **2 defeitos ALTOS** (exibição literal de `nan min` na Aba 1 em recorte válido; contradição numérica `OR = 1,54` vs `1.06x`), **6 defeitos MÉDIOS** (Outubro marcado como `"Teste OOT"`, 11 warnings de depreciação `use_container_width` por rerun, falta de tratamento para arquivos ausentes, gráficos em branco sem aviso, valores hardcoded e cobertura de testes de apenas **~9,1%**) e **53 erros de linting no `ruff check`**.

---

## 2. Relatório de Testes Executados

### 2.1 Suíte Existente (`pytest -v`) e Cobertura Medida
- **Comando:** `.\.venv\Scripts\python.exe -m pytest -v --tb=short`
- **Resultado:** **4 passed in 14.44s** (`tests/test_ingestion.py`: 1 teste; `tests/test_features_and_monitoring.py`: 3 testes).
- **Cobertura estimada via módulo `trace` do Python** (`pytest-cov` não está instalado):

| Arquivo | Linhas Executadas / ~Não-Vazias | Cobertura Estimada |
| :--- | ---: | ---: |
| `app/design_system.py` | 0 / ~669 | **0,0%** |
| `app/streamlit_app.py` | 0 / ~1.045 | **0,0%** |
| `src/eda.py` | 0 / ~209 | **0,0%** |
| `src/modeling/train_models.py` | 45 / ~376 | **12,0%** |
| `src/features/build_features.py` | 59 / ~300 | **19,7%** |
| `src/monitoring/drift.py` | 38 / ~151 | **25,2%** |
| `src/query_s3.py` | 19 / ~63 | **30,2%** *(apenas imports)* |
| `src/ingestion/vra_ingest.py` | 117 / ~235 | **49,8%** |
| **TOTAL** | **278 / ~3.048** | **~9,1%** |

### 2.2 Análise Estática (`ruff check`)
- **Comando:** `.\.venv\Scripts\ruff.exe check --statistics .`
- **Resultado:** **REPROVADO (Exit code 1 — 53 erros):** `38x C408`, `6x ISC004`, `2x UP035`, `2x RUF046`, `2x RUF100`, `1x F541`, `1x UP037`, `1x F401` (`FONT_SANS` não utilizado em `app/streamlit_app.py:34`).

### 2.3 Suíte Funcional Prática Executada (`AppTest` + Simulador + Consistência + Resiliência)
Total: **39 cenários executados — 30 Aprovados, 9 Reprovados.**

| Grupo | ID | Cenário Testado | Status | Evidência de Execução |
| :--- | :--- | :--- | :---: | :--- |
| **AppTest UI** | AT-01..04 | Inicialização, 4 abas, widgets e KPIs default (`789.695`, `9.02%`) | **PASS** | 0 exceções; **11 warnings** `use_container_width` por rerun |
| **Filtros** | AT-05..10 | Filtros vazios (`[]`), único (`GLO` → `6.94%`), restritos e Alta Temporada | **PASS** | 0 exceções; `st.warning` em vazios; gráficos vazios em `OUTRAS+Alta+Madrugada` |
| **Simulador UI** | AT-11..13 | Troca Origem=Destino (`SBSP` ajusta destino para `SBGR`), Natal 23h, Madrugada 0h | **PASS** | 0 exceções na UI |
| **Simulador Edge** | **SIM-01** | Rota **default** `TAM` `SBGR->SBSP` (18/12/2025, 19h) | **FAIL** | `prob=14.90%`, **`atraso_ols=nan min`** (mascarado na UI como `0.0m`) |
| **Simulador Edge** | **SIM-04** | `PTB` `SBGR->SBSP` Dez 22h, 70 assentos | **FAIL** | `prob=21.73%`, **`atraso_ols=nan min`** |
| **Simulador Edge** | SIM-02,03,05..09 | `SBGR->SBGR`, `ACN` Natal, categorias inexistentes, assentos `-50`/`0`/`9999`, rota inexistente `SBGR->SBKP` | **PASS*** | Sem crash, porém `predict_single_flight` não valida `origem != destino` nem `assentos <= 0` |
| **Simulador Gauge** | SIM-GAUGE | Saturação do Gauge `[0, 35%]` em 80 combinações de pico | **PASS** | 0/80 > 35% no simulador atual (máx `21.73%`); *nota cruzada: risco latente quando `DS-01` for corrigido* |
| **Consistência** | NUM-01,03,05,06 | Volumetria `789.695`, gap Set–Nov (`0.43 p.p.`), OLS csv vs json, nulos em `predictions` | **PASS** | 100% consistente |
| **Consistência** | **NUM-02** | Briefing/KPIs vs `glm_odds_ratios.csv` | **FAIL** | `alta_temporada` OR: Briefing `1,54` vs Aba 3 GLM `1.06` |
| **Consistência** | **NUM-04** | Região `"Teste OOT"` em `fig_cal` vs split real | **FAIL** | Split `test` = `['2025-11', '2025-12']`, gráfico sombreia `2025-10` (`val`) |
| **Consistência** | **NUM-07** | Rotas em `route_stats` com `atraso_medio = NaN` | **FAIL** | **18 rotas** com `atraso_medio = NaN` (incluindo `SBGR->SBSP` e `SBBR->SBRP` com 54 voos) |
| **Consistência** | **NUM-08** | Gráficos `emp_viz`/`orig_viz` em `OUTRAS+Alta+Madrugada` (142 voos) | **FAIL** | **0 barras** renderizadas sem aviso ao usuário |
| **Consistência** | **NUM-09** | `ACN + Alta Temporada + Madrugada` (4 voos, 100% cancelados) | **FAIL** | Exibe literalmente **`nan min`** no KPI e no rodapé de telemetria |
| **Resiliência** | **RES-01..02** | Artefatos ausentes em `data/gold/`, `reports/` ou `models/` | **FAIL** | `FileNotFoundError` não tratado (stack trace cru) |
| **Módulos `src/`** | SRC-01..05 | Edge cases em `calculate_psi`, `ECE`, `YearMonth`, `parse_vra_csv` | **PASS** | Comportamento seguro em todos os 5 casos |

---

## 3. Catálogo de Bugs e Problemas Encontrados

| ID | Severidade | Arquivo / Componente | Evidência de Execução | Recomendação |
| :--- | :--- | :--- | :--- | :--- |
| **QA-01** | **CRÍTICA** | `app/streamlit_app.py` (L165–174, L700–745, L801) | Estado default do Simulador seleciona `SBGR -> SBSP` (1 único voo no histórico, `atraso_medio = NaN`). `predict_single_flight` retorna `atraso_ols = NaN`, mascarado por `max(0.0, nan) == 0.0` como `0.0m` + `Rota SBGR->SBSP: 100.0%`. Afeta 18 rotas. | Exigir `voos_realizados >= 30` em `route_stats` (fallback para origem caso contrário), tratar `np.isnan(atraso_ols)` e definir rota default comercial (ex.: `SBGR -> SBRJ`) |
| **QA-02** | **ALTA** | `app/streamlit_app.py` (L434, L441, L678–680) | Recorte `ACN + Alta Temporada + Madrugada` (4 voos cancelados) renderiza literalmente `Atraso médio realizados: nan min` na Aba 1 | Verificar `realizados.empty or pd.isna(atraso_med)` e exibir `"N/D"` |
| **QA-03** | **ALTA** | `app/streamlit_app.py` (Abas 1 e 3), `reports/glm_odds_ratios.csv` | Briefing da Aba 1 exibe `OR = 1,54` para alta temporada (univariado EDA) sem qualificação, contradizendo `1.06x` do GLM na Aba 3 | Explicitar no Briefing que `1,54` é OR bruto anual e `1,06` é OR ajustado Jan–Ago |
| **QA-04** | **MÉDIA** | `app/streamlit_app.py` (L420, L1028–1035) | `fig_cal.add_vrect(x0="2025-10", x1="2025-12")` marca Outubro (`val`) como `"Teste OOT"` | Ajustar `x0="2025-11"` (ou faixa separada para Validação Set–Out) |
| **QA-05** | **MÉDIA** | `app/streamlit_app.py` (11 ocorrências) | 11 warnings por rerun no Streamlit 1.69.0: `use_container_width will be removed after 2025-12-31` | Migrar para `width="stretch"` nas 11 chamadas |
| **QA-06** | **MÉDIA** | `app/streamlit_app.py` (`load_dashboard_data`, `load_models`) | Testes `RES-01`/`RES-02` levantaram `FileNotFoundError` sem tratamento | Envolver carga em `try/except` com `st.error(...)` orientativo + `st.stop()` |
| **QA-07** | **MÉDIA** | `app/streamlit_app.py` (L586–675) | `OUTRAS + Alta Temp + Madrugada` (142 voos) gera 0 barras em `emp_viz` (`>=1000`) e `orig_viz` (`>=3000`) sem aviso | Exibir `st.info(...)` ou adaptar threshold mínimo dinamicamente |
| **QA-08** | **MÉDIA** | `app/streamlit_app.py` (L389, L435–470, L989–995) | `0.7130` e `789.695` hardcoded; KPI `"Pico Sazonal (Dezembro)"` estático ao lado de 3 KPIs filtrados | Calcular dinamicamente de `preds`/`monitoring` e rotular benchmarks fixos claramente |
| **QA-09** | **MÉDIA** | `tests/*`, `pyproject.toml` | Apenas 4 testes unitários (~9,1% cobertura total; 0% em `app/` e `src/eda.py`); sem `pytest-cov` | Adicionar `pytest-cov` e suíte automatizada com `AppTest`, edge cases do simulador e contratos de dados |
| **QA-10** | **BAIXA** | Todo o repositório | `ruff check .` falha com 53 apontamentos (incl. `F401`, `F541`, `ISC004`, `38x C408`) | Corrigir erros via `ruff check --fix` e padronizar regras no `pyproject.toml` |
| **QA-11** | **BAIXA** | `app/streamlit_app.py` (L199–317, L345–408) | Filtros da sidebar silenciosos nas Abas 2–4; `predict_single_flight` aceita `origem == destino` e `assentos <= 0` | Adicionar aviso de escopo na sidebar e validação defensiva em `predict_single_flight` |
| **QA-12** | **INFORMATIVA** | `app/streamlit_app.py` (L134–174, L811–815) | Rótulo `"SINAIS HISTÓRICOS (ZERO LEAKAGE)"` no Simulador usa médias anuais completas de 2025 | Corrigir nomenclatura ou substituir por janela móvel real de 30 dias |

---

## 4. Lacunas de Cobertura e Recomendações de QA

- **Cenários não cobertos pela suíte do repositório:** testes E2E em navegador (executados nesta auditoria pelo Agente Visual), integração HTTP ANAC / AWS S3 mockada, reprodutibilidade ponta a ponta de retreinamento e testes de carga/memória multiusuário no Streamlit.
- **Prioridades de QA:**
  1. **P0:** Corrigir `QA-01` (`SBGR->SBSP` / `NaN` mascarado em 18 rotas) e `QA-02` (`nan min` na Aba 1).
  2. **P1:** Alinhar `QA-03` (`OR 1,54` vs `1.06x`), corrigir `QA-04` (`vrect` OOT), migrar `use_container_width` (`QA-05`) e tratar ausência de artefatos (`QA-06`).
  3. **P2:** Eliminar valores hardcoded (`QA-08`), tratar gráficos vazios (`QA-07`), zerar falhas do `ruff` (`QA-10`) e elevar cobertura de testes automatizados com `AppTest` + `pytest-cov` para ≥ 70% em `src/`.
