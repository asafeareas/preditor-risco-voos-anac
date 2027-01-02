# Relatório de Monitoramento de Estabilidade (PSI) e Drift Mensal — 2025

Referência (*baseline*): período de treino **Jan–Ago 2025** (`split = train`).
Critérios de PSI: `< 0.10` **Estável** | `0.10–0.25` **Atenção (Drift Moderado)** | `>= 0.25` **Crítico (Drift Severo)**.

## 1. Desempenho e Calibração Mês a Mês (Baixa vs. Alta Temporada)
| Mês | Split | Temporada | Voos | Risco Real | Prob. Média Prevista | Gap (p.p.) | ROC-AUC | PR-AUC | Brier (LGBM Cal.) | MAE OLS (min) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-01 | `train` | Alta | 69.711 | 9.44% | 8.43% | +1.01 | 0.7052 | 0.2377 | 0.08067 | 13.63 |
| 2025-02 | `train` | Baixa | 61.166 | 11.44% | 9.49% | +1.95 | 0.7280 | 0.2984 | 0.09386 | 14.93 |
| 2025-03 | `train` | Baixa | 64.250 | 6.91% | 7.45% | -0.54 | 0.6881 | 0.1892 | 0.06117 | 12.41 |
| 2025-04 | `train` | Baixa | 63.943 | 8.88% | 7.39% | +1.48 | 0.6938 | 0.2130 | 0.07736 | 12.89 |
| 2025-05 | `train` | Baixa | 65.863 | 6.85% | 6.82% | +0.04 | 0.6778 | 0.1453 | 0.06198 | 12.03 |
| 2025-06 | `train` | Baixa | 64.475 | 7.75% | 6.97% | +0.78 | 0.7014 | 0.1985 | 0.06828 | 11.96 |
| 2025-07 | `train` | Alta | 68.476 | 8.14% | 7.53% | +0.61 | 0.6895 | 0.2010 | 0.07125 | 12.59 |
| 2025-08 | `train` | Baixa | 66.572 | 6.40% | 7.62% | -1.22 | 0.6566 | 0.1408 | 0.05828 | 11.11 |
| 2025-09 | `val` | Baixa | 65.346 | 7.38% | 7.38% | +0.00 | 0.6459 | 0.1325 | 0.06687 | 11.38 |
| 2025-10 | `val` | Baixa | 67.617 | 8.24% | 8.17% | +0.07 | 0.6538 | 0.1613 | 0.07336 | 12.12 |
| 2025-11 | `test` | Baixa | 63.467 | 8.56% | 7.22% | +1.33 | 0.6597 | 0.1643 | 0.07619 | 13.01 |
| 2025-12 | `test` | Alta | 68.809 | 17.99% | 10.64% | +7.35 | 0.5481 | 0.2109 | 0.15235 | 19.81 |

## 2. Population Stability Index (PSI) — Score e Features-Chave
| Mês | Split | PSI Score | Status Score | PSI Empresa 30d | PSI Origem 30d | PSI Rota 30d | PSI Voos/Hora |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 2025-01 | `train` | 0.0499 | Estável | 2.2012 | 0.3752 | 0.0658 | 0.0032 |
| 2025-02 | `train` | 0.1698 | Atenção (Drift Moderado) | 0.9914 | 0.8102 | 0.2448 | 0.0045 |
| 2025-03 | `train` | 0.0097 | Estável | 0.2916 | 0.1174 | 0.0123 | 0.0040 |
| 2025-04 | `train` | 0.0166 | Estável | 1.1675 | 0.1104 | 0.0281 | 0.0025 |
| 2025-05 | `train` | 0.0713 | Estável | 0.8862 | 0.3631 | 0.0915 | 0.0020 |
| 2025-06 | `train` | 0.0417 | Estável | 0.6484 | 0.3228 | 0.1127 | 0.0009 |
| 2025-07 | `train` | 0.0032 | Estável | 0.5279 | 0.1289 | 0.0103 | 0.0039 |
| 2025-08 | `train` | 0.0014 | Estável | 1.0157 | 0.3882 | 0.0943 | 0.0022 |
| 2025-09 | `val` | 0.0108 | Estável | 2.0390 | 0.7961 | 0.2511 | 0.0035 |
| 2025-10 | `val` | 0.0224 | Estável | 1.6463 | 0.1813 | 0.0188 | 0.0040 |
| 2025-11 | `test` | 0.0341 | Estável | 4.0874 | 0.4175 | 0.0960 | 0.0105 |
| 2025-12 | `test` | 0.7585 | Crítico (Drift Severo) | 5.1265 | 1.8835 | 1.1399 | 0.0067 |

## 3. Diagnóstico Executivo de Drift
- No mês de pico (**2025-12**, *test*), a taxa real de risco subiu para **17.99%**, enquanto a probabilidade média prevista foi de **10.64%** (gap de **+7.35 p.p.**).
- O PSI do score em 2025-12 atingiu **0.7585** (*Crítico (Drift Severo)*), demonstrando a necessidade de **recalibração periódica (Platt/Isotonic)** e **retreino com janela deslizante** antes dos meses de pico (dezembro/janeiro/julho).
