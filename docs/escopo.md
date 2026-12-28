# Escopo Técnico e de Negócio — Preditor de Risco de Voos (ANAC VRA)

## 1. Problema de Negócio
Atrasos relevantes e cancelamentos de voos comerciais geram impacto direto para passageiros, agências de viagens corporativas e companhias aéreas (reacomodações, multas, perda de conexões e desgaste de marca).

Este projeto transforma os dados públicos oficiais da aviação civil brasileira em um **produto de dados ponta a ponta** que:
- Quantifica o **risco probabilístico calibrado** de um voo sofrer atraso > 30 minutos ou cancelamento;
- Estima o **tempo esperado de atraso** (em minutos) para voos realizados;
- Explica os **fatores estatisticamente significativos** (companhia, aeroporto, rota, faixa horária, sazonalidade e histórico recente);
- Acompanha a **saúde do modelo ao longo do tempo** (monitoramento de *data drift* e degradação sazonal).

---

## 2. Análise das Bases de Dados Públicas

### 2.1 Base Principal: ANAC — Voo Regular Ativo (VRA)
- **Fonte oficial:** Portal de Dados Abertos da ANAC (`https://sistemas.anac.gov.br/dadosabertos/` → *Voos e operações aéreas* → *Voo Regular Ativo (VRA)*).
- **Granularidade:** 1 linha por etapa de voo regular no Brasil, atualizada mensalmente.
- **Formato e cuidados técnicos na ingestão:**
  - Arquivos mensais em CSV com delimitador `;` e codificação `UTF-8` (frequentemente com BOM);
  - Alguns lotes possuem linhas iniciais de metadados antes do cabeçalho padrão — o pipeline de ingestão deve detectar e tratar isso automaticamente;
  - Horários expressos no **horário de Brasília**.

#### Principais Colunas do VRA
| Coluna | Descrição | Uso no Projeto |
| :--- | :--- | :--- |
| `Sigla ICAO Empresa Aérea` / `Empresa Aérea` | Código ICAO de 3 letras e nome da companhia | Feature categórica + agregações históricas |
| `Número Voo` | Identificador numérico do voo | Rastreio de frequência/rota |
| `Código DI` | Natureza da autorização da etapa (regular, extra, etc.) | Filtro de escopo (voos regulares de passageiros) |
| `Código Tipo Linha` | Nacional (`N`), Internacional (`I`), Regional (`R`), Cargueira (`C`) | Filtro (foco em voos domésticos/passageiros) |
| `Modelo Equipamento` & `Número de Assentos` | Porte da aeronave | Feature operacional |
| `Sigla ICAO Aeroporto Origem` / `Destino` | Código ICAO de 4 letras (ex.: `SBGR`, `SBSP`, `SBRJ`) | Features de origem, destino e par de rota |
| `Partida Prevista` / `Chegada Prevista` | Data e hora planejadas | Derivação de faixa horária, dia da semana, mês, duração prevista |
| `Partida Real` / `Chegada Real` | Data e hora efetivas | **Apenas para construir o alvo (target)** — nunca como feature |
| `Situação Voo` | `REALIZADO` ou `CANCELADO` | Definição do alvo de cancelamento |
| `Código Justificativa` | Motivo oficial de atraso/cancelamento | **Apenas para EDA pós-fato** — proibido como feature (data leakage) |

### 2.2 Bases Complementares (Enriquecimento)
- **Calendário Nacional de Feriados e Alta Temporada (Brasil):** feriados nacionais, vésperas e meses de pico (janeiro, julho, dezembro) via biblioteca `holidays` (BR).
- **Metadados de Aeroportos Brasileiros (ANAC / ICAO):** mapeamento de código ICAO para UF, região e porte do aeroporto (hub vs. regional).

---

## 3. Estratégia de Modelagem Estatística

Para unir rigor estatístico com utilidade prática de negócio, o projeto trabalha com **duas frentes complementares de regressão**:

### Frente A — Regressão Linear (OLS / GLM Contínuo) para Duração do Atraso (minutos)
- **Variável alvo (`y_reg`):** `atraso_partida_min = (Partida Real - Partida Prevista)` em minutos (para voos realizados).
- **Cuidados estatísticos essenciais:**
  - A distribuição de atrasos em minutos é fortemente **assimétrica à direita** (cauda longa de grandes atrasos e valores negativos para partidas antecipadas).
  - Por isso, além da **Regressão Linear clássica (OLS)** como baseline interpretável (avaliando $R^2$ ajustado, RMSE, MAE, VIF para multicolinearidade e diagnóstico de resíduos/heterocedasticidade com erros-padrão robustos HC3), aplicaremos **transformação logarítmica** (`log1p(max(0, atraso))`) ou **GLM Gamma/Tweedie** para comparar aderência e estabilidade das previsões.
  - Interpretação direta dos coeficientes ($\beta$) e intervalos de confiança de 95%: quantos minutos extras em média cada faixa horária, aeroporto ou companhia adiciona ao atraso.

### Frente B — GLM Binomial (Regressão Logística) + Modelo Desafiante Calibrado
- **Variável alvo (`y_clf`):** `1` se o voo atrasou **> 30 minutos** ou foi **cancelado**; `0` caso contrário.
- **Baseline estatístico (`statsmodels`):** Regressão Logística com interpretação de **Odds Ratios**, p-valores e intervalos de confiança.
- **Modelo desafiante:** LightGBM com **calibração de probabilidades** (Platt / Isotonic Regression).
- **Métricas de avaliação:** Brier Score, Log-Loss, Curva de Calibração, ROC-AUC e PR-AUC.

### Validação Rigorosa (Zero Data Leakage)
- **Split estritamente temporal:**
  - Treino: primeiros 10–12 meses;
  - Validação/Calibração: 2 meses subsequentes;
  - Teste fora do tempo (*Out-of-Time*): últimos 2–3 meses (incluindo transição de temporada).
- **Features históricas (janelas móveis):** taxas médias de atraso da rota/companhia/aeroporto calculadas **exclusivamente com dados estritamente anteriores** à data do voo.

---

## 4. Arquitetura AWS (Free Tier) & Monitoramento
- **Amazon S3:**
  - `s3://<bucket>/raw/` — CSVs brutos da ANAC particionados por ano/mês;
  - `s3://<bucket>/silver/` — Parquet limpo e tipado;
  - `s3://<bucket>/gold/` — tabelas de features, previsões e métricas de monitoramento.
- **Amazon Athena:** consultas SQL diretas sobre as camadas `silver` e `gold`.
- **Monitoramento Contínuo (`src/monitoring`):**
  - Cálculo de **PSI (Population Stability Index)** nas variáveis-chave e na distribuição de scores mês a mês;
  - Acompanhamento de Brier Score, PR-AUC e MAE ao longo dos meses (comparando baixa vs. alta temporada).

---

## 5. Plano de Execução — 72 Horas

1. **Dia 1 (0–24h):** Ingestão automatizada ANAC VRA + limpeza Parquet (`raw → silver`) + upload S3 / queries Athena + EDA com testes estatísticos de hipótese.
2. **Dia 2 (24–48h):** Feature engineering temporal (`gold`) + Regressão Linear (OLS/diagnóstico) + GLM Binomial + LightGBM calibrado + módulo de monitoramento (PSI) + *Model Card*.
3. **Dia 3 (48–72h):** App Streamlit (Simulador de Risco + Painel de Monitoramento) + Relatório Executivo de Negócio + Deploy + Revisão final para entrevista.
