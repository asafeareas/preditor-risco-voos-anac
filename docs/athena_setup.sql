-- =============================================================================
-- Amazon Athena — Setup do Data Lake ANAC (VRA) sobre Parquet particionado
-- Camadas cobertas: silver (particionada) e gold (features, predictions, monitoring)
-- Substitua <SEU_BUCKET_S3> pelo nome do seu bucket (ex.: preditor-voos-anac-asafe)
-- =============================================================================

CREATE DATABASE IF NOT EXISTS voos_anac_db;

-- -----------------------------------------------------------------------------
-- 1. CAMADA SILVER — Voos VRA limpos e tipados (Hive partitioning: ano/mes)
-- Nota: ano_referencia e mes_referencia são gravados como INT64 (BIGINT) no Parquet;
--       partição `mes` é STRING para compatibilidade com diretórios zero-padded (mes=01..12).
-- -----------------------------------------------------------------------------
CREATE EXTERNAL TABLE IF NOT EXISTS voos_anac_db.vra_silver (
    icao_empresa STRING,
    empresa_aerea STRING,
    numero_voo STRING,
    codigo_di STRING,
    codigo_tipo_linha STRING,
    modelo_equipamento STRING,
    numero_assentos BIGINT,
    icao_origem STRING,
    descricao_origem STRING,
    partida_prevista TIMESTAMP,
    partida_real TIMESTAMP,
    icao_destino STRING,
    descricao_destino STRING,
    chegada_prevista TIMESTAMP,
    chegada_real TIMESTAMP,
    situacao_voo STRING,
    justificativa STRING,
    referencia STRING,
    situacao_partida STRING,
    situacao_chegada STRING,
    codeshare STRING,
    atraso_partida_min DOUBLE,
    atraso_chegada_min DOUBLE,
    voo_cancelado BOOLEAN,
    alvo_atraso_30m_ou_cancelado TINYINT,
    ano_referencia BIGINT,
    mes_referencia BIGINT
)
PARTITIONED BY (
    ano INT,
    mes STRING
)
STORED AS PARQUET
LOCATION 's3://<SEU_BUCKET_S3>/silver/';

-- Descobre automaticamente todas as partições ano=YYYY/mes=MM no S3:
MSCK REPAIR TABLE voos_anac_db.vra_silver;

-- -----------------------------------------------------------------------------
-- 2. CAMADA GOLD — Features Temporais (features_voos_2025.parquet)
-- -----------------------------------------------------------------------------
CREATE EXTERNAL TABLE IF NOT EXISTS voos_anac_db.gold_features (
    ano INT,
    mes INT,
    data_partida TIMESTAMP,
    partida_prevista TIMESTAMP,
    icao_empresa STRING,
    icao_origem STRING,
    icao_destino STRING,
    rota STRING,
    hora_partida INT,
    dia_semana INT,
    numero_assentos DOUBLE,
    duracao_prevista_min DOUBLE,
    voos_origem_hora DOUBLE,
    taxa_risco_empresa_30d DOUBLE,
    atraso_medio_empresa_30d DOUBLE,
    taxa_risco_origem_30d DOUBLE,
    atraso_medio_origem_30d DOUBLE,
    vol_voos_origem_30d DOUBLE,
    taxa_risco_rota_30d DOUBLE,
    atraso_medio_rota_30d DOUBLE,
    alvo_atraso_min DOUBLE,
    voo_cancelado BOOLEAN,
    alvo_risco INT,
    faixa_horaria STRING,
    fim_de_semana TINYINT,
    alta_temporada TINYINT,
    hub_origem TINYINT,
    hub_destino TINYINT,
    feriado TINYINT,
    vespera_feriado TINYINT,
    split STRING
)
STORED AS PARQUET
LOCATION 's3://<SEU_BUCKET_S3>/gold/features/';

-- -----------------------------------------------------------------------------
-- 3. CAMADA GOLD — Previsões Calibradas (predictions_2025.parquet)
-- -----------------------------------------------------------------------------
CREATE EXTERNAL TABLE IF NOT EXISTS voos_anac_db.gold_predictions (
    ano INT,
    mes INT,
    data_partida TIMESTAMP,
    split STRING,
    icao_empresa STRING,
    icao_origem STRING,
    icao_destino STRING,
    faixa_horaria STRING,
    alta_temporada TINYINT,
    voos_origem_hora DOUBLE,
    duracao_prevista_min DOUBLE,
    taxa_risco_empresa_30d DOUBLE,
    taxa_risco_origem_30d DOUBLE,
    taxa_risco_rota_30d DOUBLE,
    alvo_atraso_min DOUBLE,
    voo_cancelado BOOLEAN,
    alvo_risco INT,
    pred_atraso_min_ols DOUBLE,
    prob_glm DOUBLE,
    prob_lgbm_raw DOUBLE,
    prob_lgbm_cal DOUBLE
)
STORED AS PARQUET
LOCATION 's3://<SEU_BUCKET_S3>/gold/predictions/';

-- -----------------------------------------------------------------------------
-- 4. CAMADA GOLD — Monitoramento Mensal & PSI (monitoring_monthly.parquet)
-- -----------------------------------------------------------------------------
CREATE EXTERNAL TABLE IF NOT EXISTS voos_anac_db.gold_monitoring_monthly (
    ano_mes STRING,
    ano BIGINT,
    mes BIGINT,
    split STRING,
    temporada STRING,
    voos BIGINT,
    taxa_real_pct DOUBLE,
    prob_media_lgbm_cal_pct DOUBLE,
    gap_calibracao_pp DOUBLE,
    roc_auc_lgbm DOUBLE,
    pr_auc_lgbm DOUBLE,
    brier_lgbm_cal DOUBLE,
    brier_glm DOUBLE,
    mae_ols_min DOUBLE,
    psi_prob_lgbm_cal DOUBLE,
    psi_taxa_risco_empresa_30d DOUBLE,
    psi_taxa_risco_origem_30d DOUBLE,
    psi_taxa_risco_rota_30d DOUBLE,
    psi_voos_origem_hora DOUBLE,
    psi_duracao_prevista_min DOUBLE,
    status_psi_score STRING
)
STORED AS PARQUET
LOCATION 's3://<SEU_BUCKET_S3>/gold/monitoring/';

-- -----------------------------------------------------------------------------
-- 5. CONSULTA ANALÍTICA DE VALIDAÇÃO (alinhada ao recorte oficial da camada gold)
-- -----------------------------------------------------------------------------
SELECT
    icao_empresa,
    COUNT(*) AS total_voos,
    ROUND(100.0 * AVG(CAST(alvo_atraso_30m_ou_cancelado AS DOUBLE)), 2) AS pct_risco_atraso_ou_cancel,
    ROUND(AVG(CASE WHEN NOT voo_cancelado THEN atraso_partida_min END), 2) AS atraso_medio_min
FROM voos_anac_db.vra_silver
WHERE codigo_tipo_linha = 'N'
  AND partida_prevista IS NOT NULL
  AND icao_empresa IS NOT NULL
  AND icao_origem IS NOT NULL
  AND icao_destino IS NOT NULL
GROUP BY icao_empresa
HAVING COUNT(*) >= 1000
ORDER BY pct_risco_atraso_ou_cancel DESC;
