"""Rotas da API."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from app.schemas import AnalisarRequest, AnalisarResponse
from app.servico_analise import AnalisadorSentimentos

logger = logging.getLogger(__name__)

router = APIRouter()


def obter_analisador(request: Request) -> AnalisadorSentimentos:
    return request.app.state.analisador


@router.get("/saude")
def saude() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/analisar",
    response_model=AnalisarResponse,
    summary="Analisa as emoções de um ou mais textos",
    responses={
        422: {"description": "Texto vazio, lista vazia ou textos contendo apenas espaços."},
        500: {"description": "Falha inesperada ao executar o modelo de análise."},
    },
)
def analisar(
    payload: AnalisarRequest,
    analisador: Annotated[AnalisadorSentimentos, Depends(obter_analisador)],
) -> AnalisarResponse:
    """Analisa as emoções de um texto ou de uma lista de textos.

    O campo `textos` aceita tanto uma string quanto uma lista de strings —
    a resposta tem sempre o mesmo formato, com uma análise por texto, na
    ordem enviada.

    Para cada texto, retorna a emoção dominante e as 28 emoções do dataset
    GoEmotions (Google) ordenadas por probabilidade, traduzidas para
    português e agrupadas por nível de confiança (alta ≥ 50%, média ≥ 10%,
    baixa < 10%).
    """
    try:
        resultados = analisador.analisar_varios(payload.textos)
    except Exception:
        logger.exception("Erro ao executar o modelo de análise de sentimentos")
        raise HTTPException(
            status_code=500,
            detail="Erro interno ao analisar os textos. Tente novamente.",
        )

    return AnalisarResponse(
        total_textos_analisados=len(resultados),
        resultados=resultados,
    )
