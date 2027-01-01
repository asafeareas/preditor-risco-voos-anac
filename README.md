# Preditor de Risco de Atraso e Cancelamento de Voos no Brasil (ANAC — VRA)

> *Nome comercial definitivo em definição — repositório inicial estruturado para execução em sprint de 72 horas.*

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
│   ├── ingestion/      # Download e padronização dos dados ANAC (VRA) + upload S3
│   ├── features/       # Engenharia de atributos estritamente temporal (sem leakage)
│   ├── modeling/       # Regressão Linear (OLS), GLM Binomial, LightGBM e calibração
│   └── monitoring/     # Cálculo de PSI, calibração mensal e relatórios de drift
├── tests/              # Testes unitários e validação de dados
├── pyproject.toml      # Dependências e configuração do pacote Python
└── README.md
```

---

## Cronograma de Execução (72 Horas)

- **Dia 1 (0–24h) — Dados, AWS & EDA Estatística:** ingestão dos últimos 12–18 meses do VRA (ANAC), pipeline `raw → silver → gold` (Parquet local + Amazon S3/Athena) e EDA com testes de hipótese.
- **Dia 2 (24–48h) — Modelagem Estatística, Calibração & Monitoramento:** *feature engineering* temporal, Regressão Linear (duração do atraso) + GLM Binomial/LightGBM calibrado (risco de atraso/cancelamento), monitoramento de drift (PSI) e *Model Card*.
- **Dia 3 (48–72h) — Produto, Storytelling & Deploy:** app Streamlit (Simulador + Monitoramento), relatório executivo orientado a negócio, deploy online e revisão final.

Para detalhes completos das bases públicas, estratégia estatística e regras de negócio, consulte [docs/escopo.md](docs/escopo.md).
