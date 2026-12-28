-- =============================================================================
-- Amazon Athena — Setup do Data Lake ANAC (VRA) sobre Parquet particionado
-- Bucket padrão: s3://preditor-voos-anac-asafe/
-- =============================================================================

CREATE DATABASE IF NOT EXISTS voos_anac_db;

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
    ano_referencia INT,
    mes_referencia INT
)
PARTITIONED BY (
    ano INT,
    mes INT
)
STORED AS PARQUET
LOCATION 's3://preditor-voos-anac-asafe/silver/';

-- Descobre automaticamente todas as partições ano=YYYY/mes=MM no S3:
MSCK REPAIR TABLE voos_anac_db.vra_silver;

-- Consulta analítica de validação: taxa de atraso (>30m) ou cancelamento por companhia
SELECT
    icao_empresa,
    COUNT(*) AS total_voos,
    ROUND(100.0 * AVG(CAST(alvo_atraso_30m_ou_cancelado AS DOUBLE)), 2) AS pct_risco_atraso_ou_cancel,
    ROUND(AVG(CASE WHEN NOT voo_cancelado THEN atraso_partida_min END), 2) AS atraso_medio_min
FROM voos_anac_db.vra_silver
WHERE codigo_tipo_linha = 'N'
GROUP BY icao_empresa
HAVING COUNT(*) >= 1000
ORDER BY pct_risco_atraso_ou_cancel DESC;
