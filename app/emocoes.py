"""Domínio de emoções: tradução, níveis de confiança e montagem da análise.

Módulo puro (sem dependência de transformers), o que facilita testes isolados.
"""

from app.config import LIMITE_CONFIANCA_ALTA, LIMITE_CONFIANCA_MEDIA
from app.schemas import AnaliseEmocional, EmocaoDetectada, ResumoConfianca

# As 28 emoções do dataset GoEmotions (Google), inglês -> português
TRADUCAO_EMOCOES: dict[str, str] = {
    "admiration": "admiração",
    "amusement": "diversão",
    "anger": "raiva",
    "annoyance": "irritação",
    "approval": "aprovação",
    "caring": "cuidado",
    "confusion": "confusão",
    "curiosity": "curiosidade",
    "desire": "desejo",
    "disappointment": "decepção",
    "disapproval": "desaprovação",
    "disgust": "nojo",
    "embarrassment": "vergonha",
    "excitement": "empolgação",
    "fear": "medo",
    "gratitude": "gratidão",
    "grief": "tristeza profunda",
    "joy": "alegria",
    "love": "amor",
    "nervousness": "nervosismo",
    "optimism": "otimismo",
    "pride": "orgulho",
    "realization": "percepção",
    "relief": "alívio",
    "remorse": "remorso",
    "sadness": "tristeza",
    "surprise": "surpresa",
    "neutral": "neutro",
}


def traduzir(emocao_original: str) -> str:
    return TRADUCAO_EMOCOES.get(emocao_original, emocao_original)


def classificar_nivel(score: float) -> str:
    if score >= LIMITE_CONFIANCA_ALTA:
        return "alta"
    if score >= LIMITE_CONFIANCA_MEDIA:
        return "média"
    return "baixa"


def montar_analise(texto: str, resultados_brutos: list[dict]) -> AnaliseEmocional:
    """Transforma a saída bruta do modelo ([{'label', 'score'}, ...]) na análise completa."""
    ordenados = sorted(resultados_brutos, key=lambda r: r["score"], reverse=True)

    emocoes = [
        EmocaoDetectada(
            emocao=traduzir(r["label"]),
            percentual=round(r["score"] * 100, 2),
            nivel=classificar_nivel(r["score"]),
        )
        for r in ordenados
    ]

    resumo = ResumoConfianca(
        emocoes_alta_confianca=sum(1 for e in emocoes if e.nivel == "alta"),
        emocoes_media_confianca=sum(1 for e in emocoes if e.nivel == "média"),
        emocoes_baixa_confianca=sum(1 for e in emocoes if e.nivel == "baixa"),
    )

    dominante = emocoes[0]
    return AnaliseEmocional(
        texto=texto,
        emocao_dominante=dominante.emocao,
        percentual_dominante=dominante.percentual,
        resumo=resumo,
        todas_emocoes=emocoes,
    )
