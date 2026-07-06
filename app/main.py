"""Ponto de entrada da API de Análise de Sentimentos (GoEmotions)."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import NOME_MODELO
from app.routes import router
from app.servico_analise import AnalisadorSentimentos

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pré-carrega o modelo (~500MB) antes de aceitar requisições,
    # evitando latência alta na primeira chamada.
    logger.info("Carregando modelo %s...", NOME_MODELO)
    app.state.analisador = AnalisadorSentimentos(NOME_MODELO)
    app.state.analisador.carregar()
    logger.info("Modelo carregado. API pronta.")
    yield


app = FastAPI(
    title="API de Análise de Sentimentos (GoEmotions)",
    description=(
        "Classifica textos nas 28 emoções do dataset GoEmotions (Google), "
        "com resultados traduzidos para português."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
