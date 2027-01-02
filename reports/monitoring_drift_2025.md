# Relatório de Monitoramento de Estabilidade (PSI) e Drift Mensal — 2025

Referência (*baseline*): período de treino **Jan–Ago 2025** (`split = train`).
Critérios de PSI: `< 0.10` **Estável** | `0.10–0.25` **Atenção (Drift Moderado)** | `>= 0.25` **Crítico (Drift Severo)**.

## 1. Desempenho e Calibração Mês a Mês (Baixa vs. Alta Temporada)
| Mês | Split | Temporada | Voos | Risco Real | Prob. Média Prevista | Gap (p.p.) | ROC-AUC | PR-AUC | Brier (LGBM Cal.) | MAE OLS (min) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-01 | `train` | Alta | 69.711 | 9.44% | 8.52% | +0.92 | 0.7027 | 0.2330 | 0.08077 | 13.63 |
| 2025-02 | `train` | Baixa | 61.166 | 11.44% | 9.68% | +1.76 | 0.7251 | 0.2943 | 0.09388 | 14.92 |
| 2025-03 | `train` | Baixa | 64.250 | 6.91% | 7.56% | -0.65 | 0.6813 | 0.1832 | 0.06132 | 12.40 |
| 2025-04 | `train` | Baixa | 63.943 | 8.88% | 7.50% | +1.37 | 0.6851 | 0.2057 | 0.07752 | 12.89 |
| 2025-05 | `train` | Baixa | 65.863 | 6.85% | 6.92% | -0.07 | 0.6746 | 0.1434 | 0.06204 | 12.05 |
| 2025-06 | `train` | Baixa | 64.475 | 7.75% | 7.08% | +0.66 | 0.6970 | 0.1939 | 0.06834 | 11.97 |
| 2025-07 | `train` | Alta | 68.476 | 8.14% | 7.60% | +0.53 | 0.6821 | 0.1925 | 0.07146 | 12.60 |
| 2025-08 | `train` | Baixa | 66.572 | 6.40% | 7.64% | -1.24 | 0.6598 | 0.1428 | 0.05820 | 11.11 |
| 2025-09 | `val` | Baixa | 65.346 | 7.38% | 7.38% | -0.00 | 0.6476 | 0.1319 | 0.06689 | 11.38 |
| 2025-10 | `val` | Baixa | 67.617 | 8.24% | 8.13% | +0.11 | 0.6525 | 0.1612 | 0.07336 | 12.13 |
| 2025-11 | `test` | Baixa | 63.467 | 8.56% | 7.40% | +1.15 | 0.6592 | 0.1635 | 0.07612 | 13.04 |
| 2025-12 | `test` | Alta | 68.809 | 17.99% | 10.91% | +7.08 | 0.5482 | 0.2130 | 0.15192 | 19.86 |

## 2. Population Stability Index (PSI) — Score e Features-Chave
| Mês | Split | PSI Score | Status Score | PSI Empresa 30d | PSI Origem 30d | PSI Rota 30d | PSI Voos/Hora |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 2025-01 | `train` | 0.0488 | Estável | 2.2012 | 0.3752 | 0.0658 | 0.0077 |
| 2025-02 | `train` | 0.1805 | Atenção (Drift Moderado) | 0.9914 | 0.8102 | 0.2448 | 0.0045 |
| 2025-03 | `train` | 0.0083 | Estável | 0.2916 | 0.1174 | 0.0123 | 0.0035 |
| 2025-04 | `train` | 0.0174 | Estável | 1.1675 | 0.1104 | 0.0281 | 0.0023 |
| 2025-05 | `train` | 0.0718 | Estável | 0.8862 | 0.3631 | 0.0915 | 0.0030 |
| 2025-06 | `train` | 0.0385 | Estável | 0.6484 | 0.3228 | 0.1127 | 0.0013 |
| 2025-07 | `train` | 0.0043 | Estável | 0.5279 | 0.1289 | 0.0103 | 0.0028 |
| 2025-08 | `train` | 0.0027 | Estável | 1.0157 | 0.3882 | 0.0943 | 0.0033 |
| 2025-09 | `val` | 0.0188 | Estável | 2.0390 | 0.7961 | 0.2511 | 0.0066 |
| 2025-10 | `val` | 0.0112 | Estável | 1.6463 | 0.1813 | 0.0188 | 0.0046 |
| 2025-11 | `test` | 0.0246 | Estável | 4.0874 | 0.4175 | 0.0960 | 0.0127 |
| 2025-12 | `test` | 0.8178 | Crítico (Drift Severo) | 5.1265 | 1.8835 | 1.1399 | 0.0048 |

## 3. Diagnóstico Executivo de Drift
- No mês de pico (**2025-12**, *test*), a taxa real de risco subiu para **17.99%**, enquanto a probabilidade média prevista foi de **10.91%** (gap de **+7.08 p.p.**).
- O PSI do score em 2025-12 atingiu **0.8178** (*Crítico (Drift Severo)*), demonstrando a necessidade de **recalibração periódica (Platt/Isotonic)** e **retreino com janela deslizante** antes dos meses de pico (dezembro/janeiro/julho).
