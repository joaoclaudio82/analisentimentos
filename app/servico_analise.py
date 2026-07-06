"""Serviço de análise de sentimentos: encapsula o modelo GoEmotions."""

from transformers import pipeline

from app.emocoes import montar_analise
from app.schemas import AnaliseEmocional


class AnalisadorSentimentos:
    """Dono do pipeline HuggingFace. Carrega o modelo uma única vez e o reutiliza."""

    def __init__(self, nome_modelo: str):
        self._nome_modelo = nome_modelo
        self._classificador = None

    def carregar(self) -> None:
        if self._classificador is None:
            self._classificador = pipeline(
                task="text-classification",
                model=self._nome_modelo,
                top_k=None,  # retorna as 28 emoções com suas probabilidades
            )

    def analisar_varios(self, textos: list[str]) -> list[AnaliseEmocional]:
        self.carregar()
        return [montar_analise(texto, self._classificador(texto)[0]) for texto in textos]
