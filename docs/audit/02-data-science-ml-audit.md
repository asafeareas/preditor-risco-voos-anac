# Auditoria Científica, Estatística e de Machine Learning

**Agente:** AGENTE 02 — Cientista de Dados e Machine Learning  
**Projeto:** Aviation Intelligence / Preditor de Risco de Voos — ANAC VRA 2025  
**Escopo Auditado:** Ingestão (`src/ingestion/vra_ingest.py`), EDA (`src/eda.py`), Engenharia de Atributos (`src/features/build_features.py`), Modelagem & Calibração (`src/modeling/train_models.py`), Monitoramento (`src/monitoring/drift.py`), Simulador/Inferência (`app/streamlit_app.py`), Datasets (`data/silver`, `data/gold`), Modelos (`models/lgbm_calibrated.joblib`, `models/ols_params.json`) e Relatórios (`docs/model_card.md`, `reports/*`).  
**Método:** Auditoria *read-only* baseada exclusivamente em inspeção de código-fonte e consultas/recomputações verificáveis sobre os arquivos Parquet, CSV, JSON e Joblib do repositório.

---

## 1. Diagnóstico da Qualidade dos Dados

A inspeção direta das 12 partições da camada Silver (`data/silver/ano=2025/mes=01..12/*.parquet`, **1.006.113 registros totais**) e da camada Gold (`data/gold/features_voos_2025.parquet`, **789.695 registros**) revelou boa integridade estrutural básica (zero duplicatas exatas, zero nulos em `chegada_prevista` e `numero_assentos` no recorte final), porém com **lacunas relevantes de filtragem, outliers não sanitizados no alvo e distorções de cobertura**:

| Dimensão | Achado Verificado nos Dados | Volume / Magnitude | Impacto Analítico |
| :--- | :--- | :--- | :--- |
| **Composição Silver** | `N` (Doméstico Regular): 805.217 (80,03%); `I` (Internacional): 163.708 (16,27%); `G` (Carga Int.): 21.470 (2,13%); `C` (Carga Dom.): 15.258 (1,52%); `NULL`: 460 (0,05%) | 1.006.113 linhas | Recorte `codigo_tipo_linha = 'N'` é coerente com o escopo doméstico, mas exclui tráfego concorrente de pista/pátio no cálculo de congestionamento. |
| **Descarte Silencioso** | Voos domésticos (`N`) com `partida_prevista IS NULL` descartados no `WHERE` de `build_features.py` e `eda.py` | **15.522 voos** (1,93% dos domésticos; 100% `REALIZADO` com `partida_real` preenchida) | Seleção amostral não documentada; voos extras/não programados desaparecem sem registro no Model Card. |
| **Assentos Zerados** | `numero_assentos == 0` em voos classificados como `'N'` (ex.: `SID` 2.282 voos com 22,04% de risco; `BPC` 270; `MWM` 148; `TTL` 12) | **2.712 voos** (0,34%) | Entram no OLS/GLM/LGBM como aeronaves de 0 assentos (prováveis cargueiros/reposicionamento mal classificados), distorcendo o efeito linear de `numero_assentos`. |
| **Outliers Extremos de Atraso** | `atraso_partida_min` varia de **`-1.475 min`** (-24,6h) a **`+44.635 min`** (+31 dias, erro de digitação de mês: `2025-01-03` vs `2025-02-03`). Total fora de `[-120, 1440]`: **385 voos realizados** (`376 < -120`, `9 > 1440`). | 385 voos | (1) Na `build_features.py`, os 9 voos `> 1440 min` viram `alvo_atraso_min = NULL`, mas **mantêm `alvo_risco = 1`**; (2) na `eda.py`, as médias por companhia/aeroporto/horário **não removem esses outliers**, contaminando por ex. `SBFI` (12,24 min). |
| **Duplicidades** | 0 linhas exatamente duplicadas; **2 pares duplicados** na chave `(icao_empresa, numero_voo, icao_origem, icao_destino, partida_prevista)` | 2 registros | Impacto desprezível (0,0003%), mas sem deduplicação explícita no pipeline. |
| **Consistência Temporal** | **25 voos** têm `EXTRACT(MONTH FROM partida_prevista) != mes_referencia`, incluindo **1 voo de `2026-01-01 00:35:00`** classificado em `mes = 12` (`mes_referencia`). | 25 voos | `mes` e `split` usam `mes_referencia` (partição do arquivo ANAC) em vez do timestamp real `partida_prevista`. |
| **Cobertura de Congestionamento** | `voos_origem_hora` conta apenas voos `'N'`, ignorando internacionais/cargueiros na mesma pista/terminal. | **SBGR: 32,50%** excluídos; **SBGL: 28,80%**; **SBKP: 10,42%** | Subestima sistematicamente o congestionamento nos maiores hubs internacionais do país. |
| **Cold Start (Jan/2025)** | Sem dados de Dez/2024 para alimentar a janela móvel de 30 dias. Em `2025-01-01` (1.695 voos), `vol_voos_origem_30d = 0.0` e todas as taxas são exatamente o prior `0.09`. Em Jan 1–7 (15.267 voos), `vol_voos_origem_30d` médio é **`354,3`** vs **`3.664,6`** em Fev–Dez (10x menor). | ~69.711 voos (Jan) | Explica o PSI extremo de `taxa_risco_empresa_30d = 2.2012` no próprio mês 1 do treino e corrompe a distribuição de `vol_voos_origem_30d`. |

---

## 2. Avaliação da Metodologia e Engenharia de Atributos

### Pontos Positivos Verificados
- **Estrutura de janela móvel estritamente passada:** `RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING` (`src/features/build_features.py`, linhas 130–205) impede corretamente o vazamento intra-dia (*same-day target leakage*) no cálculo das médias móveis.
- **Exclusão de variáveis pós-evento:** `partida_real`, `chegada_real`, `situacao_voo`, `justificativa` e `atraso_chegada_min` não entram como features.
- **Uso de erros-padrão robustos HC3 no OLS:** justificado estatisticamente pela heterocedasticidade severa confirmada pelo teste de Breusch-Pagan ($LM = 9.564{,}41$, $p < 10^{-300}$) e resíduos altamente assimétricos ($\text{skew} = 12{,}72$, $\text{curtose} = 376{,}06$).

### Fragilidades Metodológicas Graves
1. **Multicolinearidade severa ignorada na inferência estatística (`VIF = 16,768`):**
   - `reports/ols_vif.csv` registra **`taxa_risco_empresa_30d` com `VIF = 16.768`** e **`atraso_medio_empresa_30d` com `VIF = 7.882`**.
   - A inclusão simultânea de `taxa_risco_*_30d`, `atraso_medio_*_30d` e dummies `emp_*` infla variâncias e **inverte sinais econômicos/operacionais**: no OLS (`reports/ols_coefficients.csv`), `taxa_risco_empresa_30d` tem $\beta = -3{,}15$ min ($SE = 8{,}24$, $p = 0{,}702$) e `taxa_risco_rota_30d` tem $\beta = -5{,}52$ min ($SE = 8{,}85$, $p = 0{,}533$); no GLM (`reports/glm_odds_ratios.csv`), `atraso_medio_empresa_30d` tem $\beta = -0{,}007$ ($OR = 0{,}993$, $p = 0{,}099$).
   - Apesar disso, `docs/model_card.md` e a Aba 3 do dashboard omitem o `VIF = 16.768`.
2. **Inclusão da feature numérica `mes` em árvore de decisão sob split temporal:**
   - `LGBM_NUMERIC_COLS` inclui `"mes"` (`src/modeling/train_models.py`, linha 77), que atinge **9ª maior importância por ganho (`12.380,4`, 185 splits)** em `reports/lgbm_feature_importance.csv`.
   - Como `train` cobre apenas `mes ∈ [1, 8]`, qualquer mês em `val` (9–10) ou `test` (11–12) cai na mesma folha terminal de `mes > 7.5` (Agosto, mês de menor risco do ano: 6,40%). Árvores de decisão não extrapolam sazonalidade ordinal fora do domínio de treino — agravado por `alta_temporada` ter ficado com ganho irrelevante (`286,8`, 8 splits).
3. **Contradição estrutural da variável `alta_temporada` entre EDA/Dashboard e Modelos:**
   - O dashboard (Aba 1) e `reports/relatorio_executivo.md` afirmam que *"Alta temporada eleva a chance de falha em +54% (OR = 1,54)"*. Esse `OR = 1,543` vem da **EDA univariada sobre o ano inteiro** (puxada por Dezembro = 17,99%).
   - Porém, nos modelos treinados em Jan–Ago (onde `alta_temporada` contém apenas Jan = 9,44% e Jul = 8,14%), o efeito estimado é **nulo no OLS** ($\beta = -0{,}014$ min, $p = 0{,}884$) e **10x menor no GLM** ($OR = 1{,}056$).

---

## 3. Auditoria de Treinamento, Validação, Calibração e Consistência Treino vs. Simulador

### 3.1 Frente A (Regressão): Comparação Injusta de Targets, Erro Matemático no Duan Smearing e Poder Preditivo Nulo
- **Comparação em targets diferentes:** em `src/modeling/train_models.py` (linhas 178–199), o OLS é avaliado sobre `y_val`/`y_test` originais (incluindo adiantamentos negativos, mediana `-2,0 min`), enquanto o Log-OLS + Duan Smearing é avaliado sobre `np.maximum(0.0, y_val)`/`np.maximum(0.0, y_test)`. Ainda assim, `docs/model_card.md` (Seção 3.1), `reports/relatorio_executivo.md` e a Aba 4 do dashboard comparam ambos lado a lado proclamando redução de MAE de `16,58 → 13,61 min`.
- **Erro matemático na fórmula de Duan Smearing:** para $z = \log(1 + y)$, a retransformação não-viesada de Duan é $\hat{y} = \exp(\hat{z}) \cdot \hat{\phi} - 1$, onde $\hat{\phi} = \frac{1}{n}\sum \exp(e_i) = 3{,}5012$. O código (linhas 173–174) implementou erroneamente `np.expm1(pred_log) * duan_smearing`, isto é, $(\exp(\hat{z}) - 1) \cdot \hat{\phi}$, introduzindo viés sistemático de $-(\hat{\phi} - 1) = -2{,}50$ min (média prevista `5,02` vs real `7,63` em `val`).
- **Comparação justa (recomputada no mesmo target):**

| Modelo | Target Avaliado | Val MAE | Val RMSE | Val $R^2$ | Test MAE | Test RMSE | Test $R^2$ | Média Prev. (Test) vs Real |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Baseline Constante (Média Treino `3,61m`)** | Original `y` | — | — | — | **16,153** | 34,196 | — | 3,61 vs 7,41 |
| **OLS HC3** | Original `y` | 11,757 | 26,614 | `0,02550` | 16,577 | 33,381 | `0,02006` | — |
| **OLS HC3 clipado em 0** | Positivo `max(0, y)` | **8,086** | 25,588 | `-0,01751` | **13,468** | 32,372 | `-0,01016` | 7,99 vs 12,49 |
| **Log-OLS (código — fórmula errada)** | Positivo `max(0, y)` | 8,878 | 25,355 | `0,00094` | 13,608 | 32,362 | `-0,00951` | 8,41 vs 12,49 |
| **Log-OLS (Duan corrigido)** | Positivo `max(0, y)` | 10,226 | **25,221** | **`0,01148`** | 14,688 | **32,142** | **`0,00415`** | **10,91** vs 12,49 |

> **Veredito Frente A:** Em comparação justa no target `max(0, y)`, o **OLS clipado em 0 tem MAE menor** (`8,09` e `13,47`) que o Log-OLS do código (`8,88` e `13,61`). No target original em `test`, o **OLS HC3 perde em MAE (`16,577`) para uma constante igual à média do treino (`16,153`)**, com $R^2$ OOT de apenas **`0,020`** (omitido de `metrics_summary.json` e do Model Card).

### 3.2 Frente B (Classificação): Calibração In-Sample, Overfitting do LightGBM e Colapso em Dezembro
- **Reutilização tripla do conjunto `val`:** `val` (Set–Out) é usado para (1) *early stopping* do LightGBM (`best_iteration = 81`), (2) ajuste dos calibradores `Platt` e `IsotonicRegression` (com **106 degraus**, min `0,000`, max `1,000`) e (3) seleção do vencedor pelo menor Brier Score **in-sample** no próprio `val` (`src/modeling/train_models.py`, linhas 276–306), gerando **`Val ECE = 0.00000`** artificial.
- **Overfitting do LightGBM e superioridade do GLM em OOT:**

| Split / Mês | Taxa Real | GLM ROC-AUC | LGBM Raw ROC-AUC | LGBM Iso ROC-AUC | GLM Brier | LGBM Iso Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` (Jan–Ago, n=524.456) | 8,21% | 0,6441 | 0,7043 | 0,7037 | 0,07320 | 0,07123 |
| `val` (Set–Out, n=132.963) | 7,82% | 0,6355 | 0,6511 | 0,6524* | 0,07050 | 0,06978* |
| **`test` (Nov–Dez, n=132.276)** | **13,46%** | **0,6447** | 0,6320 | 0,6313 | 0,11469 | **0,11420** |
| `Nov 2025` (n=63.467) | 8,56% | 0,6427 | 0,6468 | 0,6463 | 0,07641 | 0,07610 |
| **`Dez 2025` (n=68.809)** | **17,99%** | **0,5706** | 0,5574 | **0,5568** | 0,15000 | **0,14934** |

*\*Métrica in-sample para o calibrador isotônico.*

- O LightGBM cai **-14,7 p.p.** em ROC-AUC entre `train` (`0,7043`) e `Dez/2025` (`0,5568`), onde sua discriminação torna-se quase aleatória. O **GLM Binomial supera o LightGBM em ROC-AUC tanto no `test` agregado (`0,6447` vs `0,6313`) quanto em Dezembro (`0,5706` vs `0,5568`)**.

### 3.3 Inconsistência Crítica Treino vs. Inferência no Simulador (`app/streamlit_app.py`)
1. **Features `*_30d` substituídas por médias anuais estáticas de todo 2025 (com leakage):** no simulador, são preenchidas com médias globais de **todo o ano de 2025** (`preds`), sem suavização e **invariantes à data escolhida** — enquanto o rodapé exibe incorretamente `SINAIS HISTÓRICOS (ZERO LEAKAGE)`.
2. **`voos_origem_hora` congelado na média diária do aeroporto:** passa `orig_row["voos_hora_medio"]` (ex.: `19,1` em SBGR) **ignorando `sim_hora`**, embora SBGR varie de **`1,3` voos/h às 02h** a **`25,5` voos/h às 08h**.
3. **`vol_voos_origem_30d` fixo em `voos_anual / 12`**, ignorando sazonalidade de malha.
4. **Distorção empírica comprovada (voo real `TAM SBGR→SBRJ`, `2025-12-18 12h`):**
   - Features reais de `gold` (30d): **`p_cal = 17,61%` (ALTO RISCO)**.
   - Simulador (`streamlit_app.py`): **`p_cal = 9,02%` (RISCO MODERADO — metade do risco real!)**.
5. **Sazonalidade invertida no Simulador (`TAM SBGR→SBRJ`, quinta-feira às 19h, 174 assentos):**
   - `2025-01-16` (Jan, Alta): **`21,73%`**
   - `2025-05-15` (Mai, Baixa — mês real de 6,85%): **`17,61%`** (ALTO RISCO!)
   - `2025-08-21` / `09-18` / `10-16` / **`2025-12-18` (PICO REAL DE 17,99%)** / `2026-12-17`: todos idênticos em **`10,70%`** (**6,9 p.p. MENOR que Maio**!).

---

## 4. Identificação de Data Leakages

| Vetor Investigado | Status | Evidência Exata | Gravidade |
| :--- | :--- | :--- | :--- |
| **Janela móvel de 30 dias (`build_features.py`)** | **Sem leakage** | `RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING` exclui o dia do voo. | — |
| **Simulador usando médias globais de 2025 (`preds`)** | **Leakage de Inferência (Futuro→Passado)** | `streamlit_app.py` L130–165 agrega `alvo_risco` e `alvo_atraso_min` sobre todo 2025 (incluindo Nov–Dez) para simular qualquer data, rotulando como *"ZERO LEAKAGE"*. | **CRÍTICA** |
| **Calibração e seleção de calibrador em `val`** | **Leakage / Avaliação In-Sample** | `train_models.py` L276–306 ajusta `platt` e `iso` em `val` (já usado no early stopping) e seleciona via `brier_score_loss` no mesmo `val`, reportando `Val ECE = 0.00000`. | **ALTA** |
| **Priors bayesianos fixados com média anual de 2025** | **Leakage de Prior** | `build_features.py` L43–44 fixa `PRIOR_RISK_RATE = 0.09` e `PRIOR_DELAY_MIN = 4.5` (média anual 2025 = `0.09021` / `4.5567`), em vez da média de `train` Jan–Ago (`0.08205` / `3.6060`). | **MÉDIA** |
| **Vocabulário categórico (`cat_categories`) no `df` inteiro** | **Leakage Estrutural Leve** | `train_models.py` L243–245 aplica `.astype("category")` antes do split, expondo categorias exclusivas de `val`/`test` (`PLS`, `TTL`, `SBDO`, `SDCO`, `SWBC`, `SWGN`). | **BAIXA** |

---

## 5. Avaliação das Métricas Estatísticas e Operacionais

- **Distribuição de `prob_lgbm_cal` em `test` OOT:** min `0,0000`, P10 `0,0541`, P50 `0,1054`, P90 `0,1761`, P99 `0,2403`, max `0,6829`, com apenas **127 valores únicos** (degraus da isotônica).
- **Métricas por threshold no `test` OOT (ausentes nos relatórios do projeto):**

| Threshold | % Voos Alertados | TP | FP | FN | TN | Precisão | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0,08` (Início "Moderado") | 66,91% | 14.531 | 73.980 | 3.277 | 40.488 | 16,42% | 81,60% | 0,2733 |
| **`0,14` (Início "Alto Risco")** | **30,29%** | 7.917 | **32.150** | 9.891 | 82.318 | **19,76%** | **44,46%** | **0,2736** |
| `0,20` | 5,33% | 1.918 | 5.131 | 15.890 | 109.337 | 27,21% | 10,77% | 0,1543 |
| `0,50` | 0,14% | 79 | 106 | 17.729 | 114.362 | 42,70% | 0,44% | 0,0088 |

---

## 6. Problemas Classificados

| ID | Severidade | Arquivo / Componente | Descrição Resumida | Recomendação |
| :--- | :--- | :--- | :--- | :--- |
| **DS-01** | **CRÍTICA** | `app/streamlit_app.py` (L130–165, L224–253, L718–756) | Quebra severa de paridade treino-inferência, leakage anual nas features `*_30d`, `voos_origem_hora` congelado e sazonalidade invertida (Maio `17,61%` vs Dez `10,70%`) | Remover `mes` do LGBM; alimentar simulador com rolling 30d real / perfil sazonal passado e `voos_origem_hora` por `(origem, hora)`; corrigir rótulo `"ZERO LEAKAGE"` |
| **DS-02** | **CRÍTICA** | `src/modeling/train_models.py` (L173–199), `docs/model_card.md` | Comparação injusta OLS (`y`) vs Log-OLS (`max(0, y)`) + erro matemático na fórmula de Duan Smearing (`expm1 * phi` em vez de `exp * phi - 1`) | Corrigir Duan para `max(0, exp(pred_log) * phi - 1)` e avaliar todos os regressores no mesmo target com baseline constante e $R^2$ OOT |
| **DS-03** | **ALTA** | `src/modeling/train_models.py` (L263–306), `docs/model_card.md` | Reutilização tripla de `val` (early stopping + fit calibrador + seleção Brier in-sample), gerando `Val ECE = 0.00000` artificial | Separar splits de early stopping, fit de calibração e avaliação de calibração (ou OOF temporal); remover ECE in-sample do Model Card |
| **DS-04** | **ALTA** | `src/modeling/train_models.py` (L74–78, L250–269) | Feature numérica `mes` em árvore sob split temporal causa overfitting e colapso OOT em Dezembro (`ROC-AUC = 0,5568`, inferior ao GLM `0,6447` em `test`) | Remover `mes` ordinal com apenas 1 ano de histórico; expandir base para 2023–2025; reavaliar GLM/ensemble como campeão |
| **DS-05** | **ALTA** | `src/modeling/train_models.py` (L54–71), `reports/ols_vif.csv` | Multicolinearidade severa (`VIF = 16,77`) ignorada no OLS/GLM, invertendo sinais de `taxa_risco_empresa_30d` e `taxa_risco_rota_30d` | Remover pares colineares nos modelos explicativos até `VIF < 5` e reportar VIF no Model Card |
| **DS-06** | **ALTA** | `src/modeling/train_models.py` (L150–199), `app/streamlit_app.py` | Regressão OLS com $R^2 = 0,020$ OOT (omitido) e MAE (`16,58m`) pior que média constante (`16,15m`), exibida sem incerteza (`RMSE = 33,4m`) | Substituir estimativa pontual OLS por regressão quantílica (P50–P90) ou modelo *hurdle*/Tweedie e reportar intervalos de predição |
| **DS-07** | **MÉDIA** | `app/streamlit_app.py` (Abas 1 e 3), `reports/*` | Contradição narrativa de `alta_temporada`: `OR = 1,54` (EDA univariada anual) vs `OR = 1,06` (GLM Jan–Ago) / OLS $p = 0,88$ | Explicitar distinção entre associação marginal anual (com choque de Dez) e efeito condicional no GLM |
| **DS-08** | **MÉDIA** | `src/features/build_features.py` (L43–44, L130–205) | Priors bayesianos calibrados na média global de 2025 (`0.09`/`4.5`) + *cold start* severo em Jan/2025 (`vol_30d` 10x menor, PSI `2,20`) | Ingerir `2024-12` como *warm-up* da janela 30d e estimar priors estritamente sobre `train` |
| **DS-09** | **MÉDIA** | `src/features/build_features.py`, `src/eda.py` | Descarte silencioso de 15.522 voos (`partida_prevista IS NULL`) e 2.712 voos domésticos com `numero_assentos = 0` | Documentar funil de descarte no Model Card e filtrar/tratar aeronaves com `numero_assentos <= 0` |
| **DS-10** | **MÉDIA** | `src/ingestion/vra_ingest.py`, `src/eda.py`, `src/features/build_features.py` | 385 outliers extremos (até `+44.635 min`): 9 voos `> 1440m` mantêm `alvo_risco = 1` e médias da EDA não filtram outliers | Padronizar saneamento de anomalias `[-120, 1440]` na camada Silver antes de gerar `alvo_risco` e EDA |
| **DS-11** | **MÉDIA** | `src/features/build_features.py` (L108–123) | `voos_origem_hora` ignora voos internacionais/cargueiros, subestimando congestionamento em SBGR (`-32,5%`) e SBGL (`-28,8%`) | Calcular `voos_origem_hora` sobre todos os voos da Silver (`N+I+G+C`) antes do filtro doméstico |
| **DS-12** | **MÉDIA** | `src/modeling/train_models.py`, `docs/model_card.md`, `app/streamlit_app.py` | Ausência de matriz de confusão/Precision/Recall/Lift; limiar `14%` gera 80,2% de falsos positivos (Precisão `19,76%`) | Incluir tabela de decisão por threshold, curva Lift e calibração de limiares orientada a custo |
| **DS-13** | **BAIXA** | `src/modeling/train_models.py` (L243–245), `src/features/build_features.py` | Vocabulário categórico ajustado no dataset inteiro (expondo 6 categorias futuras) + 25 voos com mismatch de `mes_referencia` | Construir `CategoricalDtype` somente no `train` e derivar `ano`/`mes`/`split` de `partida_prevista` |
| **DS-14** | **BAIXA** | `app/streamlit_app.py` (L1020, L1054), `src/modeling/train_models.py` | PSI `0.7130` hardcoded, `vrect` OOT incluindo Outubro (`val`) e LightGBM sem `deterministic=True` | Ler PSI dinamicamente, corrigir `x0="2025-11"` e ativar `deterministic=True, force_col_wise=True` |

---

## 7. Conclusão sobre Confiabilidade Científica e Notas Fundamentadas

### Veredito Científico
O projeto apresenta **boa intenção metodológica e rigor descritivo inicial** (janela móvel 30d estritamente passada no DuckDB, split temporal, erros HC3, calibração e monitoramento PSI). Entretanto, **no estado atual, o sistema NÃO sustenta cientificamente a interpretação preditiva operacional exibida no dashboard e no Model Card**: o Simulador sofre de *train-serving skew* e sazonalidade invertida (`DS-01`), a Frente A compara targets incompatíveis com erro matemático no Duan Smearing e $R^2 = 2\%$ (`DS-02`, `DS-06`), e a Frente B seleciona calibração isotônica in-sample com LightGBM inferior ao GLM em OOT e quase aleatório em Dezembro (`DS-03`, `DS-04`).

| Dimensão | Nota (0–10) | Fundamentação Objetiva |
| :--- | :---: | :--- |
| **(a) Confiabilidade dos Dados** | **6,5 / 10** | Fonte oficial ANAC VRA íntegra (789.695 voos), schema limpo e janela 30d sem *same-day leakage*; penalizada por descarte silencioso de 15.522 voos, 2.712 voos com 0 assentos, 385 outliers extremos vazando para EDA/`alvo_risco`, exclusão de 32,5% do tráfego de SBGR no congestionamento, *cold start* em Jan/2025 e priors estimados no ano todo. |
| **(b) Confiabilidade Científica do Modelo** | **4,5 / 10** | Split temporal explícito, HC3 e transparência sobre drift em Dezembro; fortemente penalizada por `DS-01` (simulador com skew/sazonalidade invertida), `DS-02` (comparação injusta + bug Duan), `DS-03` (calibração in-sample `ECE=0.00000`), `DS-04` (`mes` causando colapso OOT do LGBM), `DS-05` (`VIF=16,77`) e `DS-06` (OLS pior que constante). |
