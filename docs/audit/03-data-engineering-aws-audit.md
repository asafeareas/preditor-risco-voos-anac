# Auditoria Técnica — Engenharia de Dados, DuckDB e AWS

**Agente:** AGENTE 03 — Engenheiro de Dados e AWS  
**Projeto:** Aviation Intelligence / Preditor de Risco de Voos — ANAC VRA 2025  
**Escopo:** Mapeamento ponta a ponta do pipeline (`raw -> silver -> gold -> modeling -> monitoring -> Streamlit`), integração AWS (S3, boto3, Athena, credenciais/regiões), DuckDB/SQL, formatos Parquet, performance/memória, integridade entre camadas e reprodutibilidade.  
**Natureza da auditoria:** 100% *read-only* (inspeção de código, metadados Parquet/PyArrow, planos `EXPLAIN` e reconciliação via DuckDB 2.0.1 no ambiente `.venv`).

---

## 1. Sumário Executivo e Nota Final

### **Nota de Infraestrutura e Pipeline de Dados: `6,8 / 10`**

- **Pontos fortes verificados:**
  - Arquitetura Medallion clara (`raw` CSV → `silver` Parquet Hive → `gold` Parquet analítico), com compressão efetiva de **12,55x** (`raw` 301,70 MB → `silver` 24,04 MB).
  - 100% de consistência de schema nas 12 partições `silver` (27 colunas, 0 perda de registros na conversão `raw -> silver`: `1.006.113` linhas).
  - Excelente desempenho do DuckDB em `src/features/build_features.py`: plano físico executa apenas **1 leitura (`READ_PARQUET`)** dos 12 arquivos em **1,77 s** para 789.695 voos.
  - Reconciliação exata de volumetria (`789.695` voos) entre `features_voos_2025.parquet`, `predictions_2025.parquet`, `monitoring_monthly.parquet`, `reports/eda_estatistica_2025.md` e `reports/metrics_summary.json`.
- **Principais penalizações (-3,2 pontos):**
  - DDL do Amazon Athena quebrado contra o Parquet físico (`INT` vs `INT64` em `ano_referencia`/`mes_referencia` — `DE-01`).
  - Divergência de métrica oficial entre `query_s3.py`/`athena_setup.sql` (`805.217` voos) e `gold`/Dashboard (`789.695` voos), distorcendo `ACN` em `-2,30 p.p.` (`DE-02`).
  - Integração AWS inconsistente: região `us-east-2` vs `us-east-1`, skip silencioso de upload S3, `gold` incompleto no S3 e `boto3` sem retry/timeouts (`DE-03`, `DE-04`, `DE-05`).
  - Dashboard anuncia S3 + DuckDB mas lê Parquet local monolítico (122,7 MB RAM + `.copy()` por interação — `DE-06`), além de `predictions_2025.parquet` inflado em `float64` (`DE-09`) e split hardcoded para 2025 (`DE-08`).

---

## 2. Mapeamento Completo do Pipeline de Dados

```mermaid
flowchart LR
    ANAC["Portal ANAC VRA<br/>(CSV ; UTF-8/Latin-1)"] -->|requests.get<br/>vra_ingest.py| RAW["data/raw/ano=2025/mes=MM/<br/>12 CSVs | 301,70 MB<br/>1.006.113 linhas"]
    RAW -->|pandas parse + cast<br/>vra_ingest.py| SILVER["data/silver/ano=2025/mes=MM/<br/>12 Parquets Snappy | 24,04 MB<br/>1.006.113 linhas | 27 cols"]
    RAW -.->|upload_to_s3 opcional<br/>default us-east-2| S3R["s3://bucket/raw/"]
    SILVER -.->|upload_to_s3 opcional<br/>default us-east-2| S3S["s3://bucket/silver/"]
    S3S -.->|DuckDB httpfs+aws<br/>query_s3.py us-east-1| QRY["Resumo SQL S3<br/>805.217 voos (sem filtro null)"]
    S3S -.->|Athena DDL<br/>docs/athena_setup.sql| ATH["voos_anac_db.vra_silver<br/>(schema incompatível INT vs INT64)"]
    SILVER -->|DuckDB + scipy<br/>src/eda.py| EDA["reports/eda_estatistica_2025.md<br/>789.695 voos"]
    SILVER -->|DuckDB window 30d + pandas<br/>build_features.py| GOLD_F["data/gold/features_voos_2025.parquet<br/>1 Parquet Snappy | 15,29 MB<br/>789.695 linhas | 31 cols"]
    GOLD_F -.->|upload_to_s3 opcional<br/>default us-east-1| S3G["s3://bucket/gold/<br/>(apenas features)"]
    GOLD_F -->|pandas + statsmodels + LightGBM<br/>train_models.py| GOLD_P["data/gold/predictions_2025.parquet<br/>1 Parquet Snappy | 26,60 MB<br/>789.695 linhas | 21 cols"]
    GOLD_F -->|train_models.py| MOD["models/lgbm_calibrated.joblib (333 KB)<br/>models/ols_params.json (1,6 KB)<br/>reports/*.csv & metrics_summary.json"]
    GOLD_P -->|pandas + sklearn<br/>src/monitoring/drift.py| GOLD_M["data/gold/monitoring_monthly.parquet<br/>1 Parquet Snappy | 14 KB | 12 linhas<br/>reports/monitoring_drift_2025.md"]
    GOLD_P -->|pd.read_parquet local<br/>app/streamlit_app.py| APP["Dashboard Streamlit<br/>(122,7 MB RAM + copy por filtro)"]
    GOLD_M --> APP
    MOD --> APP
```

### Inventário e Reconciliação Quantitativa das Camadas

| Camada / Artefato | Arquivos | Formato / Compressão | Tamanho Total | Row Groups | Linhas | Colunas | Particionamento |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `data/raw/ano=2025/mes=MM/` | 12 | CSV (`;`, sem BOM) | 301,70 MB | N/A | 1.006.113 | 21 | Hive (`ano=YYYY/mes=MM`) |
| `data/silver/ano=2025/mes=MM/` | 12 | Parquet v2.6 / Snappy | 24,04 MB | 1/arquivo | 1.006.113 | 27 | Hive (`ano=YYYY/mes=MM`) |
| `data/gold/features_voos_2025.parquet` | 1 | Parquet / Snappy | 15,29 MB | 1 | 789.695 | 31 | Nenhum (monolítico) |
| `data/gold/predictions_2025.parquet` | 1 | Parquet / Snappy | 26,60 MB | 1 | 789.695 | 21 | Nenhum (monolítico) |
| `data/gold/monitoring_monthly.parquet` | 1 | Parquet / Snappy | 0,014 MB | 1 | 12 | 21 | Nenhum (agregado) |

### Funil de Filtragem (`silver -> gold`) Verificado via DuckDB
1. **Total `silver`:** `1.006.113` registros (100,00%).
2. **Filtro `codigo_tipo_linha = 'N'`:** `805.217` registros (`-200.896`: `I`=163.708, `G`=21.470, `C`=15.258, `NULL`=460).
3. **Filtro `partida_prevista IS NOT NULL`:** `789.695` registros (`-15.522` removidos — 100% `REALIZADO` e `codigo_di != '0'`).
4. **Reconciliação `gold`:** `features_voos_2025`, `predictions_2025`, `monitoring_monthly`, `eda_estatistica_2025.md` e `metrics_summary.json` todos fecham em `789.695` voos (`9,0207%` risco; `1,7736%` cancelamento). Apenas `query_s3.py` e `athena_setup.sql` divergem (`805.217` voos).

---

## 3. Diagnóstico AWS, DuckDB e Formatos Parquet

- **Amazon Athena (`docs/athena_setup.sql`):** `ano_referencia` e `mes_referencia` estão declarados como `INT` (`INT32`), mas gravados nos Parquets `silver` como `int64` (`BIGINT`), causando falha `HIVE_BAD_DATA` no Athena. Além disso, faltam DDLs para a camada `gold` (prevista em `docs/escopo.md`) e partições `mes=01..09` zero-padded estão declaradas como `INT`.
- **Credenciais e Região AWS:** Nenhuma chave exposta no repositório (bom uso de `PROVIDER credential_chain` no DuckDB). Porém `vra_ingest.py` usa `us-east-2` como padrão enquanto `query_s3.py` e `build_features.py` usam `us-east-1`; bucket pessoal `preditor-voos-anac-asafe` hardcoded; `boto3.client` recriado por arquivo sem `Config(retries/timeouts)`.
- **DuckDB & Memória:** `build_features.py` executa bem no DuckDB (1 scan em 1,77 s), mas traz `134,1 MB` para Pandas via `.df()` e imediatamente faz `out = df.copy()` (pico ~`268 MB`), além de `ORDER BY` global desnecessário. Em `query_s3.py`, `INSTALL httpfs; INSTALL aws;` roda em toda conexão.
- **Ineficiência em `predictions_2025.parquet`:** O arquivo tem `26,60 MB` (74% maior que `features_voos_2025.parquet` mesmo com 10 colunas a menos) porque 3 colunas `float64` (`pred_atraso_min_ols`, `prob_glm`, `prob_lgbm_raw`) consomem `18,69 MB` (`70,3%` do arquivo, compressão `1,00x` em Snappy). Converter para `float32` + `ZSTD` reduz o arquivo em `>55%`.

---

## 4. Catálogo de Problemas Classificados

| ID | Severidade | Arquivo / Componente | Descrição e Evidência | Recomendação |
| :--- | :--- | :--- | :--- | :--- |
| **DE-01** | **CRÍTICA** | `docs/athena_setup.sql:35-36`, `src/ingestion/vra_ingest.py:175-176` | `ano_referencia` e `mes_referencia` declarados como `INT` no Athena mas gravados como `int64` (`BIGINT`) nos Parquets `silver` (gera `HIVE_BAD_DATA`) | Alterar para `BIGINT` no DDL Athena ou cast `int32` no `silver`; adicionar DDL da camada `gold` |
| **DE-02** | **ALTA** | `src/query_s3.py:52-57`, `docs/athena_setup.sql:49-56`, `vra_ingest.py:171` | Ausência de `partida_prevista IS NOT NULL` inclui `15.522` voos com alvo forçado a `0`, distorcendo `ACN` de `23,91%` para `21,61%` (`-2,30 p.p.`) | Alinhar filtro `partida_prevista IS NOT NULL` e tornar `alvo_atraso_30m_ou_cancelado` anulável (`Int8`/`pd.NA`) quando `atraso_partida_min IS NULL` |
| **DE-03** | **ALTA** | `vra_ingest.py`, `query_s3.py`, `build_features.py`, `train_models.py`, `drift.py` | Região AWS padrão conflitante (`us-east-2` vs `us-east-1`) e camada `gold` incompleta no S3 (sem upload de `predictions` e `monitoring`) | Centralizar config AWS em `src/config.py` (env vars, padrão `us-east-1`) e suportar upload S3 em `train_models.py` e `drift.py` |
| **DE-04** | **ALTA** | `src/ingestion/vra_ingest.py:225-245` | `if silver_path.exists() and not force: continue` pula silenciosamente o bloco `if s3_bucket:` | Desacoplar cache local da sincronização S3 (checar `head_object` ou executar upload quando `--s3-bucket` for passado) |
| **DE-05** | **MÉDIA** | `src/ingestion/vra_ingest.py:201-206`, `src/query_s3.py:31-40` | Recriação de `boto3.client` por arquivo (24x) sem `Config(retries/timeouts)` + `INSTALL httpfs/aws` em toda conexão DuckDB | Reutilizar um único `boto3.client` com `Config` de retries/timeouts; fazer `LOAD` primeiro e `INSTALL` apenas no `except` |
| **DE-06** | **ALTA** | `app/streamlit_app.py:4,128,337-345` | App declara S3 + DuckDB mas lê `predictions_2025.parquet` local inteiro (`122,7 MB` RAM) + `preds.copy()` por interação | Substituir por consultas DuckDB agregadas (local ou `s3://`) ou tabelas `gold` pré-agregadas leves |
| **DE-07** | **ALTA** | `src/ingestion/vra_ingest.py:184-198,234-240` | Download HTTP sem `Session`/retry/streaming, validação frágil (`len > 500`) e escrita não atômica | Usar `requests.Session` + backoff exponencial, validar cabeçalho CSV e persistir via `.tmp` → `os.replace()` |
| **DE-08** | **ALTA** | `src/features/build_features.py:37,275-279`, `train_models.py:48,51` | Split temporal `mes <= 8` / `<= 10` e nome `features_voos_2025.parquet` hardcoded para 2025 (quebra com leakage em dados multi-ano) | Parametrizar datas de corte explícitas (`--train-end`, `--val-end`) sobre `data_partida` e particionar `gold` |
| **DE-09** | **MÉDIA** | `src/modeling/train_models.py:441-447` | `predictions_2025.parquet` ocupa `26,60 MB` (70,3% em 3 colunas `float64` incompressíveis em Snappy) + duplica 17 colunas | Converter previsões/probabilidades para `float32`, usar compressão `ZSTD` e `row_group_size=100_000` |
| **DE-10** | **MÉDIA** | `src/features/build_features.py:92-93,267-272`, `vra_ingest.py` | 25 voos com `EXTRACT(MONTH FROM partida_prevista) != mes_referencia` (1 voo `2026-01-01` marcado `feriado=0`) + 2 registros duplicados (`AZU 9103`) | Derivar `ano`/`mes` de `partida_prevista`, passar todos os anos de `data_partida` para `holidays.Brazil` e deduplicar na camada `silver` |
| **DE-11** | **MÉDIA** | `docs/escopo.md:29`, `build_features.py`, `eda.py`, `streamlit_app.py` | Escopo `codigo_di` documentado mas não filtrado (`6.388` voos `codigo_di != '0'`) + literais numéricos hardcoded no Streamlit | Formalizar regra de `codigo_di` e calcular todos os indicadores dinamicamente na UI |
| **DE-12** | **BAIXA** | `build_features.py`, `eda.py`, `query_s3.py` | Interpolação f-string em SQL DuckDB e `con.close()` fora de `try...finally` | Usar `with duckdb.connect() as con:` e validar/parametrizar entradas SQL |
| **DE-13** | **BAIXA** | `src/ingestion/vra_ingest.py:143-148` | `pd.to_datetime(..., errors="coerce")` sem log/alerta de taxa de conversão para `NaT` | Monitorar aumento de nulos pós-parse e emitir alerta/falha acima de limiar (ex.: >1%) |
| **DE-14** | **BAIXA** | `docs/athena_setup.sql:38-41`, `build_features.py:89` | Partições `mes=01..09` declaradas como `INT` no Athena + `data_partida` salva como `timestamp[us]` em vez de `date32` | Declarar `mes STRING` no Athena e persistir `data_partida` como `date32` (ou `COPY TO` direto no DuckDB) |
| **DE-15** | **INFORMATIVA** | `tests/*`, `README.md` | Execução manual em 6 comandos sem orquestrador nem testes de contrato de schema entre camadas | Adicionar CLI/Makefile de pipeline e testes automatizados de contrato Parquet ↔ Athena |

---

## 5. Recomendações de Otimização Priorizadas

1. **P0 (Integridade Cloud & Métricas):** Corrigir `DE-01` (`BIGINT`/cast `int32` + DDL `gold`) e `DE-02` (`partida_prevista IS NOT NULL` em `query_s3.py`/`athena_setup.sql` + alvo anulável no `silver`).
2. **P1 (Sincronização AWS, Memória & Multi-Ano):** Centralizar config AWS (`DE-03`), corrigir skip de upload S3 (`DE-04`), migrar consumo do Streamlit para DuckDB/pré-agregados (`DE-06`) e parametrizar split temporal por data explícita (`DE-08`, `DE-10`).
3. **P2 (Eficiência & Resiliência):** Otimizar `predictions_2025.parquet` com `float32` + `ZSTD` (`DE-09`), usar `requests.Session` + retries + escrita atômica (`DE-07`) e adicionar testes de contrato de schema (`DE-15`).
