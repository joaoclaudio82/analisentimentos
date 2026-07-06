"""Testes de integração da API (carregam o modelo real via lifespan)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def cliente():
    # O context manager executa o lifespan: o modelo é carregado uma vez
    # e compartilhado por todos os testes deste módulo.
    with TestClient(app) as c:
        yield c


def test_saude(cliente):
    resposta = cliente.get("/saude")
    assert resposta.status_code == 200
    assert resposta.json() == {"status": "ok"}


def test_analisar_texto_unico(cliente):
    resposta = cliente.post("/analisar", json={"textos": "Estou muito feliz hoje!"})

    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["total_textos_analisados"] == 1

    analise = corpo["resultados"][0]
    assert analise["texto"] == "Estou muito feliz hoje!"
    assert len(analise["todas_emocoes"]) == 28
    assert analise["emocao_dominante"] == analise["todas_emocoes"][0]["emocao"]
    assert analise["percentual_dominante"] == analise["todas_emocoes"][0]["percentual"]


def test_analisar_multiplos_textos_preserva_ordem(cliente):
    textos = ["What a wonderful day!", "I am so angry about this."]
    resposta = cliente.post("/analisar", json={"textos": textos})

    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["total_textos_analisados"] == 2
    assert [a["texto"] for a in corpo["resultados"]] == textos
    assert corpo["resultados"][0]["emocao_dominante"] == "alegria"
    assert corpo["resultados"][1]["emocao_dominante"] == "raiva"


def test_emocoes_ordenadas_por_percentual_decrescente(cliente):
    resposta = cliente.post("/analisar", json={"textos": "I love this so much!"})

    percentuais = [e["percentual"] for e in resposta.json()["resultados"][0]["todas_emocoes"]]
    assert percentuais == sorted(percentuais, reverse=True)
    assert all(0 <= p <= 100 for p in percentuais)


def test_resposta_apenas_em_portugues(cliente):
    resposta = cliente.post("/analisar", json={"textos": "Thank you so much!"})

    analise = resposta.json()["resultados"][0]
    assert set(analise["todas_emocoes"][0].keys()) == {"emocao", "percentual", "nivel"}
    campos_antigos = {"emocao_original", "porcentagem", "probabilidade", "confianca_dominante"}
    assert not campos_antigos & set(analise.keys())
    assert analise["todas_emocoes"][0]["emocao"] in {
        "gratidão", "admiração", "alegria", "amor", "aprovação"
    }


def test_resumo_soma_28(cliente):
    resposta = cliente.post("/analisar", json={"textos": "Interesting, I did not expect that."})

    resumo = resposta.json()["resultados"][0]["resumo"]
    assert (
        resumo["emocoes_alta_confianca"]
        + resumo["emocoes_media_confianca"]
        + resumo["emocoes_baixa_confianca"]
        == 28
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"textos": ""},
        {"textos": "   "},
        {"textos": []},
        {"textos": ["válido", ""]},
        {},
    ],
)
def test_entradas_invalidas_retornam_422(cliente, payload):
    resposta = cliente.post("/analisar", json=payload)
    assert resposta.status_code == 422
