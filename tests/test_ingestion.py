"""Testes unitários para a normalização e transformação da camada silver (ANAC VRA)."""

from src.ingestion.vra_ingest import YearMonth, parse_vra_csv, transform_to_silver


def test_parse_and_transform_silver_with_metadata_line() -> None:
    sample_csv = (
        "Relatorio VRA ANAC - Exportacao\n"
        "Sigla ICAO Empresa Aérea;Número Voo;Código DI;Código Tipo Linha;"
        "Sigla ICAO Aeroporto Origem;Sigla ICAO Aeroporto Destino;"
        "Partida Prevista;Partida Real;Chegada Prevista;Chegada Real;Situação Voo\n"
        "AZU;4021;0;N;SBGR;SBRJ;15/01/2025 10:00;15/01/2025 10:45;15/01/2025 11:00;15/01/2025 11:40;REALIZADO\n"
        "GLO;1002;0;N;SBSP;SBBR;15/01/2025 12:00;;15/01/2025 13:40;;CANCELADO\n"
        "TAM;3100;0;N;SBGR;SBPA;15/01/2025 14:00;15/01/2025 14:10;15/01/2025 15:40;15/01/2025 15:45;REALIZADO\n"
    ).encode("utf-8-sig")

    df_raw = parse_vra_csv(sample_csv)
    df_silver = transform_to_silver(df_raw, YearMonth(2025, 1))

    assert len(df_silver) == 3
    assert list(df_silver["alvo_atraso_30m_ou_cancelado"]) == [1, 1, 0]
    assert df_silver.loc[0, "atraso_partida_min"] == 45.0
    assert bool(df_silver.loc[1, "voo_cancelado"]) is True
    assert df_silver.loc[2, "atraso_partida_min"] == 10.0
