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
| Modelo | $R^2$ Ajustado (Treino) | Val MAE (min) | Val RMSE (min) | Test OOT MAE (min) | Test OOT RMSE (min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **OLS Clássico (erros robustos HC3)** | 0.0288 | 11.76 | 26.61 | 16.58 | 33.38 |
| **Log-OLS (`log1p(max(0, atraso))`) + Duan Smearing** | 0.0640 | **8.88** | **25.36** | **13.61** | **32.36** |

- **Principais efeitos estimados (OLS HC3, $p < 0.001$):**
  - Faixa horária (vs. Manhã): **Tarde (+2,25 min)**, **Noite (+2,07 min)**, **Madrugada (-2,30 min)**.
  - Calendário: **Fim de semana (-2,71 min)**, **Feriado (-4,37 min)**.
  - Congestionamento: **+0,16 min** por voo adicional agendado na mesma hora no aeroporto de origem.
  - Companhia (vs. `GLO`): `ACN` (+5,59 min), `AZU` (+1,15 min), `TAM` (+0,49 min).

### 3.2 Frente B — Classificação Probabilística (Atraso > 30m ou Cancelamento)
| Modelo | Val ROC-AUC | Val PR-AUC | Val Brier | Val ECE | Test OOT ROC-AUC | Test OOT PR-AUC | Test OOT Brier | Test OOT ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GLM Binomial (Logística)** | 0.6355 | 0.1418 | 0.07050 | 0.00656 | **0.6447** | 0.1990 | 0.11469 | 0.03441 |
| **LightGBM (sem calibração)** | 0.6511 | 0.1545 | 0.07013 | 0.01125 | 0.6320 | **0.2042** | 0.11563 | 0.04348 |
| **LightGBM + Platt Scaling** | 0.6511 | 0.1545 | 0.06995 | 0.00187 | 0.6320 | 0.2042 | 0.11426 | 0.02648 |
| **LightGBM + Isotonic (Selecionado)** | **0.6524** | 0.1510 | **0.06978** | **0.00000** | 0.6313 | 0.1983 | **0.11420** | **0.02426** |

- **Principais Odds Ratios (GLM Binomial, $p < 0.001$):**
  - **Noite vs. Manhã:** `OR = 1.50` (IC 95%: `[1.46, 1.54]`) — 50% mais chance de atraso >30m ou cancelamento.
  - **Tarde vs. Manhã:** `OR = 1.38` (IC 95%: `[1.34, 1.41]`).
  - **Companhias (vs. `GLO`):** `ACN` (`OR = 2.17`), `AZU` (`OR = 1.33`), `TAM` (`OR = 1.27`).
  - **Fim de semana:** `OR = 0.69` (menor risco operacional).
- **Impacto da Calibração:** a calibração isotônica ajustada em `val` reduziu o **ECE no teste OOT em 44%** (`0.04348 → 0.02426`) e entregou o menor **Brier Score** e **Log-Loss** em ambos os splits.

---

## 4. Limitações, Riscos e Monitoramento de Drift
- **Variáveis externas ausentes:** dados meteorológicos em tempo real (METAR/TAF), fechamento de pista e manutenção não programada não estão no VRA público, limitando o teto de discriminação (ROC-AUC ~0.64–0.65).
- **Sazonalidade extrema (Dezembro):** o risco real saltou de **7,82%** (`val`, Set–Out) para **17,99%** em dezembro de 2025. Como o conjunto de treino (Jan–Ago) não contém dezembro, observa-se subestimação de probabilidade no pico de fim de ano (detalhado em `reports/monitoring_drift_2025.md`).
- **Política de Manutenção Recomendada:**
  - Monitorar mensalmente **PSI do score** e **gap de calibração**;
  - Disparar **recalibração** quando `PSI >= 0.10` ou `|gap| > 2 p.p.`;
  - Executar **retreino com janela deslizante de 12 meses** assim que o ano completo (incluindo dezembro) estiver disponível.
