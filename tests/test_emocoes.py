"""Testes unitários do domínio de emoções (sem modelo de ML)."""

from app.emocoes import TRADUCAO_EMOCOES, classificar_nivel, montar_analise, traduzir


def test_traducao_cobre_as_28_emocoes():
    assert len(TRADUCAO_EMOCOES) == 28


def test_traduzir_emocao_conhecida():
    assert traduzir("joy") == "alegria"
    assert traduzir("anger") == "raiva"


def test_traduzir_emocao_desconhecida_retorna_original():
    assert traduzir("inexistente") == "inexistente"


def test_classificar_nivel_limites():
    assert classificar_nivel(0.5) == "alta"
    assert classificar_nivel(0.51) == "alta"
    assert classificar_nivel(0.49) == "média"
    assert classificar_nivel(0.1) == "média"
    assert classificar_nivel(0.09) == "baixa"
    assert classificar_nivel(0.0) == "baixa"


def test_montar_analise_ordena_e_identifica_dominante():
    brutos = [
        {"label": "joy", "score": 0.12},
        {"label": "anger", "score": 0.85},
        {"label": "neutral", "score": 0.03},
    ]

    analise = montar_analise("texto de teste", brutos)

    assert analise.emocao_dominante == "raiva"
    assert analise.percentual_dominante == 85.0
    assert [e.emocao for e in analise.todas_emocoes] == ["raiva", "alegria", "neutro"]
    assert [e.percentual for e in analise.todas_emocoes] == [85.0, 12.0, 3.0]


def test_montar_analise_resumo_por_nivel():
    brutos = [
        {"label": "joy", "score": 0.85},
        {"label": "excitement", "score": 0.30},
        {"label": "optimism", "score": 0.15},
        {"label": "neutral", "score": 0.02},
    ]

    analise = montar_analise("texto", brutos)

    assert analise.resumo.emocoes_alta_confianca == 1
    assert analise.resumo.emocoes_media_confianca == 2
    assert analise.resumo.emocoes_baixa_confianca == 1


def test_montar_analise_saida_apenas_em_portugues():
    brutos = [{"label": "joy", "score": 0.9}, {"label": "sadness", "score": 0.05}]

    analise = montar_analise("texto", brutos)
    campos_emocao = set(analise.todas_emocoes[0].model_dump().keys())

    assert campos_emocao == {"emocao", "percentual", "nivel"}
    assert "emocao_dominante_original" not in analise.model_dump()


def test_montar_analise_arredonda_para_duas_casas():
    brutos = [{"label": "joy", "score": 0.123456}]

    analise = montar_analise("texto", brutos)

    assert analise.todas_emocoes[0].percentual == 12.35
