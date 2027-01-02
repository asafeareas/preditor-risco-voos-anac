# Model Card — Preditor de Risco de Atraso e Cancelamento de Voos (ANAC VRA 2025)

## 1. Visão Geral do Modelo
- **Objetivo:** fornecer previsões calibradas antes da decolagem para voos domésticos regulares no Brasil (`codigo_tipo_linha = 'N'`):
  - **Frente A (Regressão Contínua):** duração esperada do atraso na partida em minutos (voos realizados).
  - **Frente B (Classificação Probabilística):** probabilidade calibrada de atraso relevante (**> 30 min**) ou **cancelamento**.
- **Base de Dados:** ANAC — Voo Regular Ativo (VRA), ano completo de **2025** (**789.695 voos domésticos regulares**), armazenada em Parquet particionado no Amazon S3 (`s3://preditor-voos-anac-asafe/`) e consultada via **DuckDB** (`httpfs` + `aws`).
- **Divisão Estritamente Temporal (Zero Data Leakage):**
  - **Treino (`train`):** Jan–Ago 2025 (`524.456` voos)
  - **Validação & Calibração (`val`):** Set–Out 2025 (`132.963` voos)
  - **Teste Fora do Tempo (`test` — Out-of-Time):** Nov–Dez 2025 (`132.276` voos, incluindo pico de alta temporada de dezembro)

---

## 2. Engenharia de Atributos e Prevenção de Data Leakage
Todos os atributos são estritamente conhecidos **antes da partida prevista**:
- **Calendário & Sazonalidade:** hora prevista, faixa horária, dia da semana, fim de semana, alta temporada (Jan/Jul/Dez), feriados nacionais BR e vésperas (`holidays`).
- **Operação & Malha Aérea:** companhia aérea (ICAO), aeroportos de origem/destino, flags de principais hubs domésticos, duração prevista do voo, número de assentos e **congestionamento programado** (`voos_origem_hora`).
- **Histórico Móvel Estritamente Passado (30 dias):** taxas de risco e atrasos médios por companhia, aeroporto de origem e rota calculados em janela `RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING` com suavização bayesiana (Laplace / Empirical Bayes).
- **Variáveis explicitamente proibidas como features:** `partida_real`, `chegada_real`, `situacao_voo`, `justificativa`, `atraso_chegada_min`.

---

## 3. Resultados e Comparação de Modelos

### 3.1 Frente A — Regressão de Duração do Atraso (minutos)

**Alvo original (`y = atraso_partida_min`, incluindo partidas antecipadas):**
| Modelo | $R^2$ Val | $R^2$ Test OOT | Val MAE (min) | Val RMSE (min) | Test OOT MAE (min) | Test OOT RMSE (min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Constante (Média Treino `3,61m`)** | — | — | 12,89 | 26,96 | **16,15** | 34,20 |
| **OLS Clássico (erros robustos HC3)** | `0,0255` | `0,0201` | **11,76** | **26,61** | 16,58 | **33,38** |

**Alvo atraso positivo (`max(0, y)` — comparação justa no mesmo target):**
| Modelo | $R^2$ Val | $R^2$ Test OOT | Val MAE (min) | Val RMSE (min) | Test OOT MAE (min) | Test OOT RMSE (min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Constante (`7,77m`)** | — | — | 10,92 | 25,37 | 14,13 | 32,55 |
| **OLS HC3 clipado em `0`** | `-0,0175` | `-0,0102` | **8,09** | 25,59 | **13,47** | 32,37 |
| **Log-OLS (`log1p`) + Duan exato (`exp(z)·φ - 1`)** | **`0,0115`** | **`0,0042`** | 10,23 | **25,22** | 14,69 | **32,14** |

> **Nota metodológica (auditoria C2):** o baixo $R^2$ OOT (~`2%` no OLS) reflete a natureza estocástica de atrasos de cauda longa sem dados meteorológicos ou de rotação de aeronave. O Log-OLS com Duan exato reduz o RMSE e corrige o viés de média em `max(0, y)`, enquanto o OLS clipado em `0` apresenta menor MAE.

- **Principais efeitos estimados (OLS HC3, $p < 0.001$):**
  - Faixa horária (vs. Manhã): **Tarde (+2,25 min)**, **Noite (+2,07 min)**, **Madrugada (-2,30 min)**.
  - Calendário: **Fim de semana (-2,71 min)**, **Feriado (-4,37 min)**.
  - Congestionamento: **+0,16 min** por voo adicional agendado na mesma hora no aeroporto de origem.
  - Companhia (vs. `GLO`): `ACN` (+5,59 min), `AZU` (+1,15 min), `TAM` (+0,49 min).

### 3.2 Frente B — Classificação Probabilística (Atraso > 30m ou Cancelamento)

**Protocolo estritamente fora da amostra (auditoria A3):** `train_fit` (Jan–Jul) ajusta o LightGBM, `early_stopping` (Ago) define o número de árvores, `cal_fit` (Set) ajusta os calibradores Platt/Isotonic, `cal_eval` (Out) avalia e seleciona o calibrador **fora da amostra**, e `test` (Nov–Dez) permanece intocado. A feature `mes` ordinal foi removida do LightGBM para evitar overfitting sazonal.

| Modelo | Val OOS (Out) ROC-AUC | Val OOS PR-AUC | Val OOS Brier | Val OOS ECE | Test OOT ROC-AUC | Test OOT PR-AUC | Test OOT Brier | Test OOT ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GLM Binomial (Logística)** | 0,6359 | 0,1580 | 0,07371 | 0,00689 | **0,6461** | 0,2009 | **0,11455** | **0,03382** |
| **LightGBM (sem calibração)** | **0,6525** | **0,1612** | 0,07338 | 0,00601 | 0,6300 | **0,2015** | 0,11490 | 0,03477 |
| **LightGBM + Platt Scaling (Selecionado OOS)** | **0,6525** | **0,1612** | **0,07336** | **0,00305** | 0,6300 | **0,2015** | 0,11555 | 0,04244 |
| **LightGBM + Isotonic** | 0,6515 | 0,1530 | 0,07350 | 0,00379 | 0,6292 | 0,1949 | 0,11578 | 0,04358 |

- **Principais Odds Ratios (GLM Binomial, $p < 0.001$):**
  - **Noite vs. Manhã:** `OR = 1.50` (IC 95%: `[1.46, 1.54]`) — 50% mais chance de atraso >30m ou cancelamento.
  - **Tarde vs. Manhã:** `OR = 1.38` (IC 95%: `[1.34, 1.41]`).
  - **Companhias (vs. `GLO`):** `ACN` (`OR = 2.17`), `AZU` (`OR = 1.33`), `TAM` (`OR = 1.27`).
  - **Fim de semana:** `OR = 0.69` (menor risco operacional).
  - **Alta Temporada:** `OR ajustado = 1.06` no GLM (Jan–Ago, controlado pelas taxas móveis 30d), versus `OR bruto anual = 1.54` na EDA univariada (puxado pelo choque de dezembro).
- **Impacto da Calibração OOS:** avaliada estritamente fora da amostra (Outubro), a calibração **Platt Scaling** superou a regressão isotônica em Brier (`0,07336` vs `0,07350`), ECE (`0,00305` vs `0,00379`) e PR-AUC (`0,1612` vs `0,1530`), reduzindo o ECE de validação em ~49% sem sofrer overfitting de degraus. No teste OOT (Nov–Dez), o GLM Binomial mantém a maior discriminação global (`ROC-AUC = 0,6461`), enquanto o LightGBM+Platt lidera em `PR-AUC` (`0,2015`).

---

## 4. Limitações, Riscos e Monitoramento de Drift
- **Variáveis externas ausentes:** dados meteorológicos em tempo real (METAR/TAF), fechamento de pista e manutenção não programada não estão no VRA público, limitando o teto de discriminação (ROC-AUC ~0.64–0.65).
- **Sazonalidade extrema (Dezembro):** o risco real saltou de **7,82%** (`val`, Set–Out) para **17,99%** em dezembro de 2025. Como o conjunto de treino (Jan–Ago) não contém dezembro, observa-se subestimação de probabilidade no pico de fim de ano (detalhado em `reports/monitoring_drift_2025.md`).
- **Política de Manutenção Recomendada:**
  - Monitorar mensalmente **PSI do score** e **gap de calibração**;
  - Disparar **recalibração** quando `PSI >= 0.10` ou `|gap| > 2 p.p.`;
  - Executar **retreino com janela deslizante de 12 meses** assim que o ano completo (incluindo dezembro) estiver disponível.
