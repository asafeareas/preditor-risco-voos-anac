# Auditoria Técnica — Arquitetura de Software & System Design

**Agente:** AGENTE 01 — Arquiteto de Software e System Design  
**Revisão Cruzada:** AGENTE 06 — Auditor-Chefe  
**Projeto:** Aviation Intelligence / Preditor de Risco de Atraso e Cancelamento de Voos ANAC VRA 2025  
**Runtime verificado:** Python `3.12.10` (`.venv`)  
**Escopo:** Inspeção arquitetural completa (somente leitura) de `src/`, `app/`, `docs/`, `tests/`, `reports/`, `models/` e arquivos de configuração.

---

## 1. Resumo Executivo

O projeto demonstra uma **concepção analítica e de domínio sólida** (separação lógica em camadas Medallion `raw/silver/gold`, prevenção explícita de *data leakage* em janelas móveis SQL no DuckDB, dualidade entre modelos estatísticos interpretáveis e LightGBM calibrado, e monitoramento de drift via PSI).

Contudo, sob a ótica de **Arquitetura de Software e Engenharia de Sistemas**, o repositório apresenta características de um **protótipo de sprint (72h)** ainda não consolidado para produção:
- **Divergência entre arquitetura documentada e real:** o dashboard Streamlit e parte do pipeline (`eda.py`, `train_models.py`, `drift.py`) operam **100% em disco local**, apesar de a interface e a documentação anunciarem integração sobre AWS S3 + DuckDB.
- **Monolito de frontend acoplado à inferência:** `app/streamlit_app.py` (1.146 linhas) mistura UI, agregação analítica sobre ~790 mil linhas em memória a cada rerun, lógica duplicada de *feature engineering* e inferência direta, causando *training-serving skew* severo (confirmado na validação cruzada com os Agentes 02 e 04).
- **Fragilidade de reprodutibilidade e configuração:** ausência de lockfile (causando saltos de *major versions* no `.venv`, como `pandas 3.1.2` e `duckdb 2.0.1`), dependência implícita (`joblib`), zero suporte a variáveis de ambiente, região AWS divergente entre módulos (`us-east-1` vs `us-east-2`) e bucket pessoal hardcoded.
- **Observabilidade e segurança básicas:** nenhuma credencial exposta (ponto positivo), porém há deserialização insegura via `joblib.load()` sem verificação de integridade, interpolação direta de strings em SQL DuckDB e uso não escapado de HTML em pontos específicos do Streamlit.

---

## 2. Diagrama da Arquitetura Atual (As-Is)

```mermaid
flowchart TD
    subgraph External["Fontes Externas"]
        ANAC["Portal ANAC / SIROS (CSV VRA Mensal)"]
    end

    subgraph PipelineCLI["Execução Manual via CLI (Sem Orquestrador)"]
        ING["src/ingestion/vra_ingest.py"]
        QRY["src/query_s3.py (Ad-hoc)"]
        EDA["src/eda.py"]
        FE["src/features/build_features.py"]
        TRN["src/modeling/train_models.py"]
        MON["src/monitoring/drift.py"]
    end

    subgraph LocalFS["Filesystem Local (Parcialmente Ignorado pelo Git)"]
        LRAW["data/raw/ano=YYYY/mes=MM/*.csv"]
        LSIL["data/silver/ano=YYYY/mes=MM/*.parquet"]
        LGOLD["data/gold/features_voos_2025.parquet (15.3 MB)"]
        LPRED["data/gold/predictions_2025.parquet (26.6 MB)"]
        LMON["data/gold/monitoring_monthly.parquet (14.6 KB)"]
        LMOD["models/lgbm_calibrated.joblib + ols_params.json"]
        LREP["reports/*.md, *.csv, metrics_summary.json"]
    end

    subgraph AWS["AWS Cloud (Opcional / Parcial)"]
        S3RAW["S3: raw/ (Upload opcional)"]
        S3SIL["S3: silver/ (Upload opcional)"]
        S3GOLD["S3: gold/features_voos_2025.parquet"]
        ATH["docs/athena_setup.sql (DDL externo)"]
    end

    subgraph Frontend["Camada de Apresentação Monolítica"]
        APP["app/streamlit_app.py (1146 linhas) + app/design_system.py"]
    end

    ANAC -->|HTTP GET| ING
    ING --> LRAW
    ING --> LSIL
    ING -.->|boto3 se --s3-bucket| S3RAW
    ING -.->|boto3 se --s3-bucket| S3SIL

    S3SIL -.->|DuckDB httpfs + aws| QRY
    S3SIL -.->|Opcional via --silver-glob| FE
    S3SIL -.->|DDL externo| ATH

    LSIL -->|DuckDB local| EDA
    EDA --> LREP

    LSIL -->|DuckDB local padrão| FE
    FE --> LGOLD
    FE -.->|boto3 se --s3-bucket| S3GOLD

    LGOLD -->|Pandas local| TRN
    TRN --> LMOD
    TRN --> LPRED
    TRN --> LREP

    LPRED -->|Pandas local| MON
    MON --> LMON
    MON --> LREP

    LPRED -->|Leitura 100% local + copy por rerun| APP
    LMON -->|Leitura local| APP
    LMOD -->|joblib.load + json local| APP
    LREP -->|CSVs + JSON locais| APP
```

---

## 3. Mapeamento do Fluxo de Dados

| Etapa | Componente | Entrada | Transformação Principal | Saída | Persistência S3 | Versionado no Git? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Ingestão** | `src/ingestion/vra_ingest.py` | HTTP GET ANAC VRA CSV | Normalização de colunas, parsing de datas, cálculo de `atraso_partida_min`, `voo_cancelado`, `alvo_atraso_30m_ou_cancelado` | `data/raw/.../*.csv` e `data/silver/ano=YYYY/mes=MM/*.parquet` | Opcional (`--s3-bucket`, **bug:** pulado se silver já existe localmente sem `--force`) | Não (`.gitignore`) |
| **2. Consulta SQL** | `src/query_s3.py` | `s3://<bucket>/silver/...` | Agregação de risco por companhia via DuckDB (`httpfs` + `aws`) | `stdout` (DataFrame impresso) | Leitura S3 | N/A |
| **3. EDA** | `src/eda.py` | `data/silver/.../*.parquet` (local) | Filtro `codigo_tipo_linha='N'`, testes Qui-Quadrado, Kruskal-Wallis, Odds Ratio, quantis | `reports/eda_estatistica_2025.md` | Não suportado | Sim (`*.md`) |
| **4. Features (Gold)** | `src/features/build_features.py` | `data/silver/...` ou `s3://...` | Janelas móveis SQL 30d (`INTERVAL 30 DAYS PRECEDING AND 1 DAY PRECEDING`), suavização bayesiana, feriados BR, hubs, split temporal (`mes <= 8`, `<= 10`, `> 10`) | `data/gold/features_voos_2025.parquet` | Opcional (`--s3-bucket`) | Não (`.gitignore`) |
| **5. Modelagem** | `src/modeling/train_models.py` | `data/gold/features_voos_2025.parquet` (local) | Treino OLS HC3, Log-OLS Duan, GLM Binomial, LightGBM + calibração Platt/Isotonic; cálculo de VIF e ECE | `models/lgbm_calibrated.joblib`, `models/ols_params.json`, `data/gold/predictions_2025.parquet`, `reports/*.csv`, `reports/metrics_summary.json` | Não suportado | Parcial (`ols_params.json` e `metrics_summary.json` sim; `.joblib`, `.parquet` e `.csv` **não**) |
| **6. Monitoramento** | `src/monitoring/drift.py` | `data/gold/predictions_2025.parquet` (local) | PSI mensal (baseline `split == 'train'`), ROC-AUC, PR-AUC, Brier, MAE OLS mensal | `data/gold/monitoring_monthly.parquet`, `reports/monitoring_drift_2025.md` | Não suportado | Parcial (`.md` sim; `.parquet` **não**) |
| **7. Consumo & Inferência** | `app/streamlit_app.py` + `app/design_system.py` | `predictions_2025.parquet`, `monitoring_monthly.parquet`, `lgbm_calibrated.joblib`, `ols_params.json`, `reports/*.csv`, `metrics_summary.json` (todos locais) | Filtros interativos em memória, gráficos Plotly, inferência single-flight (`predict_single_flight`) usando médias anuais de `preds` como proxy de features 30d | Interface Web Streamlit (4 abas) | **Nenhuma** (apesar de sidebar/docstring declararem S3 + DuckDB) | N/A |

---

## 4. Catálogo de Problemas Encontrados

### Tabela Resumo

| ID | Severidade | Dimensão | Resumo do Problema | Arquivo / Componente |
| :--- | :--- | :--- | :--- | :--- |
| **ARCH-01** | **CRÍTICA** | Acoplamento / ML System Design | Duplicação de feature engineering/inferência no Streamlit + *Training-Serving Skew* (médias anuais vs rolling 30d bayesiano) | `app/streamlit_app.py`, `src/features/build_features.py`, `src/modeling/train_models.py` |
| **ARCH-02** | **ALTA** | Segurança | Deserialização insegura via `joblib.load()` sem verificação de integridade (vetor RCE) | `app/streamlit_app.py:178`, `src/modeling/train_models.py:373` |
| **ARCH-03** | **ALTA** | Arquitetura / Cloud | Divergência S3 vs Local: app depende de artefatos locais não versionados no Git (quebra em clone limpo) e não usa S3/DuckDB como documentado | `app/streamlit_app.py`, `.gitignore` |
| **ARCH-04** | **ALTA** | Dependências / Reprodutibilidade | Ausência de lockfile, upper bounds, `[build-system]` e dependência fantasma `joblib` (já causando drift de major versions no `.venv`) | `pyproject.toml`, `src/modeling/train_models.py:25`, `app/streamlit_app.py:21` |
| **ARCH-05** | **ALTA** | Segurança / Dados | Interpolação direta de strings em SQL DuckDB (`region`, `s3_glob`, `glob_path`) sem validação/sanitização | `src/query_s3.py:37,52`, `src/features/build_features.py:114`, `src/eda.py:55` |
| **ARCH-06** | **ALTA** | Performance / Escalabilidade | Cópia integral de DataFrame (~790k linhas, ~122,7 MB RAM) + 4 `groupby` a cada rerun de qualquer widget no Streamlit | `app/streamlit_app.py:126,368-660` |
| **ARCH-07** | **MÉDIA** | Configuração / AWS | Região AWS default conflitante entre módulos (`us-east-2` vs `us-east-1`) e bucket pessoal hardcoded em múltiplos arquivos | `src/ingestion/vra_ingest.py`, `src/query_s3.py`, `src/features/build_features.py`, `docs/athena_setup.sql` |
| **ARCH-08** | **MÉDIA** | Fluxo de Dados / Bugs | Bug lógico no upload S3 (`vra_ingest.py` pula upload se silver local já existe) + split temporal baseado apenas em `mes` (quebra em dados multi-ano) | `src/ingestion/vra_ingest.py`, `src/features/build_features.py` |
| **ARCH-09** | **MÉDIA** | Confiabilidade / Erros | Ausência de tratamento de erros no app, `IndexError` hardcoded para mês 12, e vazamento de conexões DuckDB sem `try/finally` | `app/streamlit_app.py`, `src/monitoring/drift.py`, `src/eda.py`, `src/features/build_features.py` |
| **ARCH-10** | **MÉDIA** | Manutenibilidade / Config | Zero suporte a variáveis de ambiente; métricas de 2025 hardcoded na UI e regras de negócio duplicadas em 4+ módulos | `app/streamlit_app.py`, `src/eda.py`, `src/features/build_features.py`, `src/monitoring/drift.py` |
| **ARCH-11** | **MÉDIA** | Segurança | Uso de `unsafe_allow_html=True` sem `html.escape()` para variáveis interpoladas na UI | `app/streamlit_app.py:827-831`, `app/design_system.py:609` |
| **ARCH-12** | **MÉDIA** | Arquitetura / Paths | Caminhos relativos ao CWD em todos os scripts `src/*` e manipulação de `sys.path` no frontend | `src/eda.py`, `src/features/build_features.py`, `src/modeling/train_models.py`, `src/monitoring/drift.py`, `app/streamlit_app.py` |
| **ARCH-13** | **MÉDIA** | Observabilidade | `logging.basicConfig()` executado em *import time* em 5 módulos; `eda.py` usa `print()`; sem logging no Streamlit | `src/*`, `app/streamlit_app.py` |
| **ARCH-14** | **BAIXA** | Cloud / DuckDB | Reinstalação de extensões DuckDB (`INSTALL httpfs/aws`) a cada conexão + criação de novo `boto3.client` por arquivo enviado | `src/query_s3.py:34-35`, `src/ingestion/vra_ingest.py:210` |
| **ARCH-15** | **BAIXA** | Organização | Monolito `streamlit_app.py` (1.146 linhas), `notebooks/` vazio com `jupyter` em `dev`, `.gitkeep` redundantes, `.egg-info` em `src/` | `app/streamlit_app.py`, `notebooks/`, `.gitkeep` |
| **ARCH-16** | **INFORMATIVA** | Operação / Pipeline | Ausência de orquestrador ou CLI unificada de pipeline (7 comandos manuais encadeados) e download HTTP sem streaming/backoff | `README.md:56-75`, `src/ingestion/vra_ingest.py:194` |

> **Nota de Validação Cruzada (Auditor-Chefe):** Na revisão inicial, o Agente 01 suspeitou de *schema drift* na coluna `justificativa` em `docs/athena_setup.sql` versus `codigo_justificativa` em `vra_ingest.py`. A inspeção direta do schema físico do Parquet `silver` (via PyArrow) confirmou que a coluna física é de fato `justificativa: large_string` (removendo esse falso positivo de `ARCH-14`); o erro real de schema no Athena está nos tipos `INT` vs `INT64` de `ano_referencia` e `mes_referencia`, documentado em `DE-01` pelo Agente 03.

---

### Detalhamento dos Principais Achados

#### `ARCH-01` — Duplicação de Feature Engineering/Inferência no Frontend e *Training-Serving Skew* `[CRÍTICA]`
- **Arquivo/Componente:** `app/streamlit_app.py` (L133–284, L719–745), `src/features/build_features.py`, `src/modeling/train_models.py`
- **Evidência:** `predict_single_flight()` reimplementa manualmente regras de `faixa_horaria`, `feriado`, `vespera_feriado`, `hub_origem`, `hub_destino`, dummies `faixa_*`/`emp_*` e inferência LightGBM + calibrador + OLS. Além disso, o simulador injeta médias anuais globais de 2025 inteiro no lugar das features rolling 30d bayesianas e aproxima `vol_origem_30d = voos / 12.0`.
- **Impacto:** Alto custo de manutenção sincronizada e distorção severa das previsões (comprovada empiricamente pelo Agente 02 em `DS-01` e pelo Agente 04 em `QA-01`).
- **Recomendação:** Extrair `src/inference/predictor.py` com contrato único de features compartilhado com `src/features/` e materializar uma tabela de *online feature store* (`data/gold/latest_rolling_features.parquet`).

#### `ARCH-02` — Deserialização Insegura via `joblib.load()` `[ALTA]`
- **Arquivo/Componente:** `app/streamlit_app.py:178`, `src/modeling/train_models.py:373`
- **Evidência:** `joblib.load()` desserializa binário baseado em `pickle` sem validação de integridade ou assinatura.
- **Impacto:** Vetor clássico de execução remota de código (RCE) caso o artefato seja adulterado em storage compartilhado/S3.
- **Recomendação:** Salvar o LightGBM em formato nativo texto/JSON (`booster_.save_model()`), serializar calibrador via JSON/`skops.io`, ou validar manifesto SHA-256 antes do carregamento.

#### `ARCH-03` — Divergência Arquitetural S3 vs Local e Falha em Clone Limpo `[ALTA]`
- **Arquivo/Componente:** `app/streamlit_app.py`, `.gitignore`
- **Evidência:** A sidebar e a docstring afirmam `DATA LAKE: AWS S3 (raw/silver/gold)` e `ENGINE SQL: DuckDB httpfs + aws`, mas o app não importa `duckdb` nem `boto3` e depende de arquivos locais ignorados pelo Git (`predictions_2025.parquet`, `lgbm_calibrated.joblib`, `reports/*.csv`), levantando `FileNotFoundError` em clone limpo.
- **Impacto:** Impossibilidade de deploy direto (Streamlit Cloud/Docker) sem etapa manual prévia e desalinhamento entre documentação e sistema real.
- **Recomendação:** Implementar camada de acesso a dados (`src/storage/repository.py`) com suporte configurável a `local` e `s3://` via variável de ambiente `DATA_BACKEND`.

#### `ARCH-04` — Gestão Frágil de Dependências, Ausência de Lockfile e Dependência Fantasma `[ALTA]`
- **Arquivo/Componente:** `pyproject.toml`, `src/modeling/train_models.py:25`, `app/streamlit_app.py:21`
- **Evidência:** Sem `[build-system]`, sem lockfile, sem upper bounds e sem declarar `joblib` (importado diretamente). O `.venv` já operou saltos de major versions: `pandas==3.1.2` (`>=2.2.0`), `duckdb==2.0.1` (`>=1.0.0`), `numpy==2.6.0` (`>=1.26.0`), `plotly==7.3.0` (`>=5.22.0`), `streamlit==1.69.0` (`>=1.36.0`).
- **Impacto:** Builds não reprodutíveis e risco de quebra silenciosa em deserialização de modelos e seletores CSS do Streamlit.
- **Recomendação:** Adicionar `[build-system]`, declarar `joblib`, definir limites superiores (`<next_major`) e versionar `uv.lock` (ou equivalente).

#### `ARCH-05` — Interpolação Direta de Strings em SQL DuckDB `[ALTA]`
- **Arquivo/Componente:** `src/query_s3.py:37,52`, `src/features/build_features.py:114`, `src/eda.py:55`
- **Evidência:** Variáveis `region`, `s3_glob` e `glob_path` são interpoladas diretamente via f-string em `con.execute(...)`.
- **Impacto:** Risco de SQL Injection no DuckDB caso parâmetros venham de entrada externa ou env vars não sanitizadas.
- **Recomendação:** Validar `region`/`bucket` com regex estrita (`^[a-z0-9-]+$`) e utilizar parâmetros bind (`$1`) em `read_parquet`.

#### `ARCH-06` — Gargalo de Memória e CPU no Streamlit por Rerun Completo `[ALTA]`
- **Arquivo/Componente:** `app/streamlit_app.py:126, 368-660`
- **Evidência:** `preds` (~789.695 linhas, ~122,7 MB em RAM) é copiado integralmente (`df_filt = preds.copy()`) a cada rerun de qualquer widget (inclusive sliders do Simulador na Aba 2), executando 4 `groupby` completos na Aba 1 mesmo fora dela.
- **Impacto:** Latência perceptível, ~245 MB RAM/sessão e baixo teto de concorrência em containers pequenos.
- **Recomendação:** Utilizar consultas DuckDB agregadas sob demanda ou cubos pré-agregados leves para a Aba 1, isolar a Aba 2 com `@st.fragment` e cachear `holidays.Brazil()`.

---

## 5. Proposta de Arquitetura Melhorada (To-Be)

```mermaid
flowchart TD
    subgraph Sources["Fontes Externas"]
        ANAC["ANAC VRA CSV (HTTP Session + Retry/Stream)"]
    end

    subgraph Orchestration["Orquestração & Config Centralizada"]
        CFG["src/config.py (Env Vars / pydantic-settings)"]
        ORCH["Pipeline CLI / Scheduler (src/pipeline.py)"]
    end

    subgraph CoreDomain["Camada de Domínio & ML (src/)"]
        ING["src/ingestion/vra_ingest.py"]
        FE["src/features/build_features.py (Feature Logic Unificada)"]
        TRN["src/modeling/train_models.py (Artefatos Seguros + SHA256)"]
        MON["src/monitoring/drift.py (PSI + Alertas)"]
        INF["src/inference/predictor.py (Motor Único de Inferência)"]
        REPO["src/storage/repository.py (Adapter Local / S3 + DuckDB)"]
    end

    subgraph DataLake["Data Lake & Feature Store (S3 ou Local)"]
        RAW["raw/ (CSV)"]
        SIL["silver/ (Parquet Hive)"]
        GOLD["gold/ (features, pre-agregados BI, latest_30d_store)"]
        REG["models/ (LGBM native + Calibrator JSON/skops + Manifest)"]
    end

    subgraph Serving["Camada de Consumo Desacoplada"]
        API["FastAPI Inference Service (Opcional / Produção)"]
        UI["Streamlit App Modular (app/views/* + @st.fragment)"]
    end

    CFG -.-> ORCH
    CFG -.-> REPO
    ANAC --> ING
    ORCH --> ING --> REPO
    ORCH --> FE --> REPO
    ORCH --> TRN --> REPO
    ORCH --> MON --> REPO

    REPO <--> RAW
    REPO <--> SIL
    REPO <--> GOLD
    REPO <--> REG

    GOLD -->|Pré-agregados leves / DuckDB| UI
    GOLD -->|latest_30d_store| INF
    REG -->|Carga segura verificada| INF
    INF --> API
    API -->|HTTP JSON| UI
    INF -.->|Modo embarcado local| UI
```

---

## 6. Nota Fundamentada de Arquitetura (0 a 10)

| Critério | Peso | Nota (0–10) | Fundamentação Baseada em Evidências |
| :--- | :---: | :---: | :--- |
| **1. Separação de Responsabilidades & Modularidade** | 20% | **5,5** | Boa divisão Medallion em `src/`, mas `streamlit_app.py` (1.146 linhas) concentra UI, analytics e inferência duplicada (*training-serving skew*). |
| **2. Fluxo de Dados & Integração Cloud (S3/DuckDB)** | 20% | **5,5** | Concepção Medallion clara, mas há desconexão entre S3 anunciado e execução 100% local, bug no upload S3 e split temporal preso a 2025. |
| **3. Reprodutibilidade, Dependências & Config** | 15% | **4,5** | Sem lockfile, sem `[build-system]`, `joblib` não declarado, drift de major versions no `.venv`, zero env vars, região AWS conflitante e KPIs hardcoded. |
| **4. Performance & Escalabilidade** | 15% | **5,5** | DuckDB bem utilizado em `build_features.py`, mas `preds.copy()` de 790k linhas + 4 `groupby` por rerun limita concorrência no Streamlit. |
| **5. Confiabilidade, Erros & Observabilidade** | 15% | **5,0** | Logging em *import time*, `eda.py` com `print()`, ausência de `try/except` no app, `IndexError` hardcoded para mês 12 e conexões DuckDB sem `try/finally`. |
| **6. Segurança** | 15% | **6,5** | Sem segredos expostos e `.gitignore` adequado; penalizado por `joblib.load()` sem integridade, SQL por f-string no DuckDB e HTML não escapado pontual. |

### **Nota Final de Arquitetura: `5,4 / 10`**
