# Relatório de EDA Estatística e Testes de Hipótese — ANAC VRA (2025)

## 1. Visão Geral da Base Doméstica Regular (`codigo_tipo_linha = 'N'`)
- **Total de voos analisados:** 789.695
- **Voos cancelados:** 14.006 (1.77%)
- **Taxa global do alvo (`atraso > 30 min ou cancelado`):** **9.02%**
- **Assimetria (skewness) do atraso em minutos (voos realizados):** `11.58` *(forte assimetria à direita)*

### Distribuição do Atraso na Partida (minutos, voos realizados)
| Quantil | P10 | P25 | Mediana (P50) | P75 | P90 | P95 | P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Minutos** | -11.0 | -7.0 | -2.0 | 7.0 | 24.0 | 41.0 | 115.0 |

> **Implicação estatística para a modelagem:** a forte assimetria positiva (`skewness > 0`) e cauda longa confirmam que a Regressão Linear (OLS) para duração do atraso deve utilizar **erros-padrão robustos à heterocedasticidade (HC3)** e ser comparada a uma especificação transformada (`log1p(max(0, atraso))`) / GLM.

---

## 2. Testes de Hipótese

### 2.1 Sazonalidade: Alta Temporada (Jan, Jul, Dez) vs. Baixa Temporada
- **Alta Temporada:** 11.85% de risco | **Baixa Temporada:** 8.02% de risco
- **Teste Qui-Quadrado:** $\chi^2 = 2735.74$, $p = < 1e-16$
- **Odds Ratio (Alta vs. Baixa):** **1.543** (IC 95%: `[1.518, 1.568]`)

### 2.2 Diferença entre Companhias Aéreas Principais (≥ 5.000 voos)
- **Teste Qui-Quadrado:** $\chi^2 = 5604.98$, $p = < 1e-16$, **V de Cramér** = `0.0847`

| Companhia (ICAO) | Voos | Risco (>30m ou Cancel.) | Cancelamento | Atraso Médio (min) |
| :--- | ---: | ---: | ---: | ---: |
| `ACN` | 16.134 | 23.91% | 13.54% | 8.67 |
| `TAM` | 263.811 | 9.29% | 1.70% | 5.53 |
| `AZU` | 283.158 | 9.11% | 1.43% | 1.96 |
| `GLO` | 219.009 | 6.94% | 1.07% | 3.96 |

### 2.3 Efeito da Faixa Horária de Partida
- **Teste Qui-Quadrado (risco binário):** $\chi^2 = 3997.17$, $p = < 1e-16$, **V de Cramér** = `0.0711`
- **Teste de Kruskal-Wallis (duração do atraso em min):** $H = 21665.76$, $p = < 1e-16$

| Faixa Horária | Voos | Risco (>30m ou Cancel.) | Atraso Médio (min) |
| :--- | ---: | ---: | ---: |
| Madrugada (00-05h) | 76.111 | 5.46% | -7.18 |
| Manhã (06-11h) | 257.974 | 7.09% | 3.18 |
| Tarde (12-17h) | 269.846 | 10.42% | 6.21 |
| Noite (18-23h) | 185.764 | 11.13% | 6.36 |

---

## 3. Evolução Mensal (Base para Monitoramento de Drift)
| Mês | Voos Domésticos | Risco (>30m ou Cancel.) | Cancelamento | Mediana Atraso (min) |
| :--- | ---: | ---: | ---: | ---: |
| 2025-01 | 69.711 | 9.44% | 2.57% | -2.0 |
| 2025-02 | 61.166 | 11.44% | 2.63% | -2.0 |
| 2025-03 | 64.250 | 6.91% | 1.37% | -3.0 |
| 2025-04 | 63.943 | 8.88% | 1.83% | -2.0 |
| 2025-05 | 65.863 | 6.85% | 1.15% | -3.0 |
| 2025-06 | 64.475 | 7.75% | 1.61% | -2.0 |
| 2025-07 | 68.476 | 8.14% | 1.75% | -2.0 |
| 2025-08 | 66.572 | 6.40% | 1.24% | -3.0 |
| 2025-09 | 65.346 | 7.38% | 1.57% | -3.0 |
| 2025-10 | 67.617 | 8.24% | 1.44% | -2.0 |
| 2025-11 | 63.467 | 8.56% | 1.23% | -1.0 |
| 2025-12 | 68.809 | 17.99% | 2.84% | 2.0 |

## 4. Top 10 Aeroportos de Origem com Maior Risco (≥ 5.000 voos)
| Aeroporto (ICAO) | Voos | Risco (>30m ou Cancel.) | Atraso Médio (min) |
| :--- | ---: | ---: | ---: |
| `SBGR` | 97.062 | 12.21% | 10.74 |
| `SBFI` | 7.219 | 9.93% | 12.24 |
| `SBCF` | 55.951 | 9.76% | 5.56 |
| `SBCT` | 25.258 | 9.66% | 3.15 |
| `SBKP` | 53.799 | 9.58% | 5.81 |
| `SBUL` | 5.143 | 9.51% | 3.10 |
| `SBSP` | 94.136 | 9.21% | 5.88 |
| `SBEG` | 11.920 | 9.09% | 3.85 |
| `SBNF` | 8.402 | 8.97% | 1.44 |
| `SBPS` | 8.705 | 8.94% | 2.94 |
