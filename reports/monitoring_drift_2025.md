# Relatório de Monitoramento de Estabilidade (PSI) e Drift Mensal — 2025

Referência (*baseline*): período de treino **Jan–Ago 2025** (`split = train`).
Critérios de PSI: `< 0.10` **Estável** | `0.10–0.25` **Atenção (Drift Moderado)** | `>= 0.25` **Crítico (Drift Severo)**.

## 1. Desempenho e Calibração Mês a Mês (Baixa vs. Alta Temporada)
| Mês | Split | Temporada | Voos | Risco Real | Prob. Média Prevista | Gap (p.p.) | ROC-AUC | PR-AUC | Brier (LGBM Cal.) | MAE OLS (min) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-01 | `train` | Alta | 69.711 | 9.44% | 11.33% | -1.89 | 0.6985 | 0.2173 | 0.08085 | 13.63 |
| 2025-02 | `train` | Baixa | 61.166 | 11.44% | 12.95% | -1.51 | 0.7200 | 0.2723 | 0.09340 | 14.92 |
| 2025-03 | `train` | Baixa | 64.250 | 6.91% | 8.98% | -2.07 | 0.6923 | 0.1806 | 0.06124 | 12.40 |
| 2025-04 | `train` | Baixa | 63.943 | 8.88% | 9.81% | -0.93 | 0.6869 | 0.2021 | 0.07682 | 12.89 |
| 2025-05 | `train` | Baixa | 65.863 | 6.85% | 8.70% | -1.84 | 0.6721 | 0.1345 | 0.06234 | 12.05 |
| 2025-06 | `train` | Baixa | 64.475 | 7.75% | 8.82% | -1.07 | 0.6971 | 0.1856 | 0.06806 | 11.97 |
| 2025-07 | `train` | Alta | 68.476 | 8.14% | 9.42% | -1.29 | 0.6902 | 0.1895 | 0.07120 | 12.60 |
| 2025-08 | `train` | Baixa | 66.572 | 6.40% | 8.04% | -1.64 | 0.7146 | 0.1716 | 0.05694 | 11.11 |
| 2025-09 | `val` | Baixa | 65.346 | 7.38% | 7.27% | +0.11 | 0.6438 | 0.1349 | 0.06661 | 11.38 |
| 2025-10 | `val` | Baixa | 67.617 | 8.24% | 8.35% | -0.11 | 0.6609 | 0.1659 | 0.07285 | 12.13 |
| 2025-11 | `test` | Baixa | 63.467 | 8.56% | 8.98% | -0.43 | 0.6463 | 0.1545 | 0.07610 | 13.04 |
| 2025-12 | `test` | Alta | 68.809 | 17.99% | 13.04% | +4.95 | 0.5568 | 0.2128 | 0.14934 | 19.89 |

## 2. Population Stability Index (PSI) — Score e Features-Chave
| Mês | Split | PSI Score | Status Score | PSI Empresa 30d | PSI Origem 30d | PSI Rota 30d | PSI Voos/Hora |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| 2025-01 | `train` | 0.0959 | Estável | 2.2012 | 0.3752 | 0.0658 | 0.0077 |
| 2025-02 | `train` | 0.2653 | Crítico (Drift Severo) | 0.9914 | 0.8102 | 0.2448 | 0.0045 |
| 2025-03 | `train` | 0.0554 | Estável | 0.2916 | 0.1174 | 0.0123 | 0.0035 |
| 2025-04 | `train` | 0.0320 | Estável | 1.1675 | 0.1104 | 0.0281 | 0.0023 |
| 2025-05 | `train` | 0.0564 | Estável | 0.8862 | 0.3631 | 0.0915 | 0.0030 |
| 2025-06 | `train` | 0.0337 | Estável | 0.6484 | 0.3228 | 0.1127 | 0.0013 |
| 2025-07 | `train` | 0.0113 | Estável | 0.5279 | 0.1289 | 0.0103 | 0.0028 |
| 2025-08 | `train` | 0.1795 | Atenção (Drift Moderado) | 1.0157 | 0.3882 | 0.0943 | 0.0033 |
| 2025-09 | `val` | 0.3447 | Crítico (Drift Severo) | 2.0390 | 0.7961 | 0.2511 | 0.0066 |
| 2025-10 | `val` | 0.1016 | Atenção (Drift Moderado) | 1.6463 | 0.1813 | 0.0188 | 0.0046 |
| 2025-11 | `test` | 0.0664 | Estável | 4.0874 | 0.4175 | 0.0960 | 0.0127 |
| 2025-12 | `test` | 0.7130 | Crítico (Drift Severo) | 5.1265 | 1.8835 | 1.1399 | 0.0048 |

## 3. Diagnóstico Executivo de Drift
- Em **dezembro de 2025** (alta temporada extrema, *Out-of-Time*), a taxa real de risco subiu para **17.99%**, enquanto a probabilidade média prevista foi de **13.04%** (gap de **+4.95 p.p.**).
- O PSI do score em dezembro atingiu **0.7130** (*Crítico (Drift Severo)*), demonstrando a necessidade de **recalibração periódica (Platt/Isotonic)** e **retreino com janela deslizante** antes dos meses de pico (dezembro/janeiro/julho).
