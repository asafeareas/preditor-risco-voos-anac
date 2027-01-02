# Preditor de Risco de Atraso e Cancelamento de Voos no Brasil (ANAC — VRA)

<p align="center">
  <img src="docs/assets/demo.gif" alt="Demonstração interativa do Dashboard Aviation Intelligence — ANAC VRA 2025" width="100%" />
</p>

<p align="center">
  <em>Tour interativo: Visão Executiva &amp; filtros dinâmicos · Simulador de Risco pré-voo (30d rolling) · Forest Plots estatísticos (GLM/OLS IC 95%) · Monitoramento de Drift &amp; PSI</em>
</p>

Projeto ponta a ponta de Ciência de Dados e Modelagem Estatística utilizando dados públicos oficiais da **ANAC (Voo Regular Ativo — VRA)** para:
1. Estimar a **duração esperada do atraso** (em minutos) via **Regressão Linear (OLS / GLM)**;
2. Prever a **probabilidade calibrada** de **atraso relevante (> 30 min) ou cancelamento** via **GLM Binomial (Regressão Logística)** e modelo desafiante (**LightGBM calibrado**);
3. Monitorar a **estabilidade e degradação do modelo** ao longo do tempo (*data drift* via PSI e métricas mensais entre baixa e alta temporada).

---

## Arquitetura do Projeto (AWS + Python)

```mermaid
flowchart LR
    ANAC["Dados Abertos ANAC (VRA CSV)"] --> ING["Ingestão Python (src/ingestion)"]
    ING --> S3R["Amazon S3 — raw/"]
    S3R --> ETL["Limpeza & Padronização Parquet"]
    ETL --> S3S["Amazon S3 — silver/"]
    S3S --> ATH["DuckDB (S3 direto) / Amazon Athena (SQL)"]
    S3S --> FE["Feature Engineering Temporal (src/features)"]
    FE --> S3G["Amazon S3 — gold/"]
    S3G --> MOD["Modelagem Estatística & Calibração (src/modeling)"]
    MOD --> MON["Monitoramento PSI & Drift (src/monitoring)"]
    MOD --> APP["App Streamlit (Simulador + Monitoramento)"]
    MON --> APP
    MOD --> REP["Relatório Executivo & Model Card"]
```

---

## Estrutura do Repositório

```text
.
├── app/                # Aplicação interativa Streamlit (Simulador + Painel de Drift)
├── docs/               # Escopo detalhado, dicionário de dados e Model Card
│   └── escopo.md
├── notebooks/          # EDA estatística e testes de hipótese
├── reports/            # Relatórios executivos e saídas de monitoramento
├── src/
│   ├── config.py       # Configuração centralizada via variáveis de ambiente e validadores SQL/AWS
│   ├── pipeline.py     # Orquestrador CLI unificado (`python -m src.pipeline run`)
│   ├── ingestion/      # Download resiliente (retries + escrita atômica) ANAC VRA + upload S3
│   ├── features/       # Engenharia de atributos estritamente temporal + Online Feature Store 30d
│   ├── modeling/       # OLS HC3 (VIF < 5), Log-OLS Duan exato, GLM Binomial e LightGBM calibrado OOS (sem pickle)
│   ├── inference/      # Motor único de inferência pré-voo com verificação SHA-256
│   └── monitoring/     # Cálculo de PSI, calibração mensal e relatórios de drift
├── tests/              # Testes unitários e validação de dados
├── pyproject.toml      # Dependências e configuração do pacote Python
└── README.md
```

---

## Como Executar o Projeto Ponta a Ponta

```bash
# Opção recomendada — Orquestrador único (ponta a ponta):
python -m src.pipeline run --skip-ingest

# Ou executando cada etapa individualmente:
# 1. Ingestão ANAC VRA (raw CSV + silver Parquet + upload opcional S3)
python -m src.ingestion.vra_ingest --start 2025-01 --end 2025-12 --s3-bucket <seu-bucket> --aws-region us-east-1

# 2. Consulta analítica direta no Amazon S3 via DuckDB (custo $0)
python -m src.query_s3 --bucket <seu-bucket> --region us-east-1

# 3. EDA Estatística e Testes de Hipótese
python -m src.eda

# 4. Engenharia de Features Temporal (camada gold + Online Feature Store 30d)
python -m src.features.build_features --s3-bucket <seu-bucket> --aws-region us-east-1

# 5. Modelagem Estatística (OLS HC3, Log-OLS Duan, GLM Binomial) + LightGBM Calibrado OOS (sem pickle)
python -m src.modeling.train_models

# 6. Monitoramento de Estabilidade (PSI) e Drift Mensal
python -m src.monitoring.drift

# 7. Dashboard Executivo Interativo (Streamlit)
streamlit run app/streamlit_app.py
```

---

## Documentação, Auditoria e Relatórios Entregues

- **Auditoria Técnica Multiagente (Resumo Executivo & Roadmap):** [docs/audit/00-executive-summary.md](docs/audit/00-executive-summary.md) | [docs/audit/06-remediation-roadmap.md](docs/audit/06-remediation-roadmap.md)

- **Escopo Técnico e de Negócio:** [docs/escopo.md](docs/escopo.md)
- **Model Card (Diagnóstico e Calibração):** [docs/model_card.md](docs/model_card.md)
- **Relatório Executivo para Stakeholders:** [reports/relatorio_executivo.md](reports/relatorio_executivo.md)
- **EDA Estatística & Testes de Hipótese (2025):** [reports/eda_estatistica_2025.md](reports/eda_estatistica_2025.md)
- **Monitoramento de Drift & PSI (2025):** [reports/monitoring_drift_2025.md](reports/monitoring_drift_2025.md)
- **Setup SQL (Amazon Athena):** [docs/athena_setup.sql](docs/athena_setup.sql)
