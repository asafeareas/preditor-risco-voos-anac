# Relatório Executivo — Preditor de Risco de Atraso e Cancelamento de Voos (ANAC 2025)

## 1. Sumário Executivo
Analisamos **789.695 voos domésticos regulares** da aviação civil brasileira em 2025 (dados oficiais da ANAC — VRA) para responder a três perguntas críticas de negócio:
1. **Onde e quando o risco de falha operacional se concentra?**
2. **Qual a probabilidade calibrada de um voo sofrer atraso > 30 minutos ou cancelamento antes da decolagem?**
3. **Como monitorar a degradação do modelo entre baixa e alta temporada?**

Em 2025, **9,02% dos voos domésticos** sofreram atraso superior a 30 minutos ou foram cancelados (**1,77% de cancelamentos**). O pipeline ponta a ponta (AWS S3 + DuckDB + Modelos Estatísticos e LightGBM Calibrado + Dashboard Streamlit) transforma esses dados em recomendações operacionais imediatas.

---

## 2. Principais Insights para Tomada de Decisão

| Alavanca | Evidência Estatística (2025) | Recomendação de Negócio |
| :--- | :--- | :--- |
| **Faixa Horária (Efeito Cascata)** | Risco dobra da madrugada (**5,46%**) para a noite (**11,13%**). No GLM Binomial, voos noturnos têm **+50% mais chance** de falha (`OR = 1.50`) e voos à tarde **+38%** (`OR = 1.38`) vs. manhã. | Priorizar embarques matutinos para viagens corporativas críticas e exigir margem mínima de **90–120 min** para conexões após 12h. |
| **Sazonalidade (Alta Temporada)** | Alta temporada (Jan, Jul, Dez) eleva a chance de falha em **+54%** (`OR = 1.54`). Em **dezembro**, o risco saltou para **17,99%** (quase 2x a média anual). | Ativar políticas preventivas de reacomodação, buffer de conexões e comunicação proativa a passageiros nos meses de pico. |
| **Companhias Aéreas** | Entre as grandes operadoras, **GOL (`6,94%`)** teve o menor risco, seguida por **Azul (`9,11%`)** e **LATAM (`9,29%`)**. Na aviação regional, **Azul Conecta (`23,91%`)** apresentou taxa de cancelamento de `13,54%`. | Incorporar o score histórico móvel de 30 dias da companhia no roteamento de passagens corporativas. |
| **Aeroportos e Congestionamento** | **Guarulhos (`SBGR`, `12,21%`)** lidera o risco entre os grandes hubs. Cada voo adicional agendado na mesma hora no aeroporto de origem adiciona em média **+0,16 min** ao atraso esperado ($p < 10^{-45}$). | Monitorar janelas de pico horário em hubs críticos (`SBGR`, `SBCF`, `SBKP`, `SBSP`). |

---

## 3. Desempenho dos Modelos (Validação Estritamente Temporal — Zero Data Leakage)
Todos os modelos foram treinados em **Jan–Ago**, calibrados em **Set–Out** e avaliados fora do tempo (*Out-of-Time*) em **Nov–Dez**:

- **Probabilidade de Risco (`>30 min` ou Cancelamento):** o **LightGBM com Calibração Isotônica** entregou o melhor **Brier Score** (`0.06978` em validação; `0.11420` no teste OOT) e reduziu o **erro de calibração (ECE) em 44%** no teste fora do tempo (`0.04348 → 0.02426`), mantendo forte alinhamento em meses estáveis (gap `< 0,5 p.p.` em Set–Nov).
- **Duração do Atraso (minutos):** devido à forte assimetria positiva dos atrasos (`skewness = 11.58`), a transformação **Log-OLS com correção de Duan** superou o **OLS clássico (HC3)**, reduzindo o MAE de **11,76 → 8,88 min** em validação e de **16,58 → 13,61 min** no teste OOT.

---

## 4. Governança, Drift e Arquitetura Custo Zero
- **Monitoramento Contínuo (PSI):** em dezembro/2025, o PSI do score atingiu **0,7130** (*Drift Severo*), com o risco real (`17,99%`) superando a probabilidade média prevista (`13,04%`). Isso estabelece uma regra clara de governança: **recalibrar o modelo sempre que `PSI >= 0.10`** e **retreinar em janela móvel de 12 meses**.
- **Arquitetura AWS Free Tier ($0):** Data Lake particionado em **Amazon S3 (`raw / silver / gold`)** integrado diretamente ao **DuckDB (`httpfs + aws`)**, viabilizando consultas analíticas SQL sobre todo o ano de 2025 sem custos adicionais de Athena/Glue.
