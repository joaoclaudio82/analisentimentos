"""Testes de validação dos schemas de entrada."""

import pytest
from pydantic import ValidationError

from app.schemas import AnalisarRequest


def test_texto_unico_vira_lista():
    req = AnalisarRequest(textos="Estou feliz!")
    assert req.textos == ["Estou feliz!"]


def test_lista_de_textos_preservada():
    req = AnalisarRequest(textos=["um", "dois"])
    assert req.textos == ["um", "dois"]


def test_textos_passam_por_trim():
    req = AnalisarRequest(textos="  com espaços  ")
    assert req.textos == ["com espaços"]


def test_lista_vazia_rejeitada():
    with pytest.raises(ValidationError, match="não pode ser vazia"):
        AnalisarRequest(textos=[])


def test_texto_vazio_rejeitado():
    with pytest.raises(ValidationError, match="vazio ou conter apenas espaços"):
        AnalisarRequest(textos="")


def test_texto_apenas_espacos_rejeitado():
    with pytest.raises(ValidationError, match="vazio ou conter apenas espaços"):
        AnalisarRequest(textos=["válido", "   "])
