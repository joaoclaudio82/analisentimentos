"""Schemas Pydantic de entrada e saída da API."""

from pydantic import BaseModel, Field, field_validator


class AnalisarRequest(BaseModel):
    """Aceita um texto único ou uma lista de textos no mesmo campo."""

    textos: str | list[str] = Field(
        description=(
            "Texto único ou lista de textos a analisar. "
            "Textos vazios ou contendo apenas espaços são rejeitados com 422."
        ),
        examples=[
            "Estou muito feliz hoje!",
            ["Que dia maravilhoso!", "Estou muito frustrado."],
        ],
    )

    @field_validator("textos", mode="before")
    @classmethod
    def normalizar_para_lista(cls, v: object) -> object:
        return [v] if isinstance(v, str) else v

    @field_validator("textos")
    @classmethod
    def validar_nao_vazio(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("A lista de textos não pode ser vazia.")
        limpos = [t.strip() for t in v]
        if any(not t for t in limpos):
            raise ValueError("Nenhum texto pode ser vazio ou conter apenas espaços.")
        return limpos


class EmocaoDetectada(BaseModel):
    """Uma das 28 emoções do GoEmotions com seu percentual para o texto."""

    emocao: str = Field(description="Nome da emoção em português.", examples=["alegria"])
    percentual: float = Field(
        description="Percentual calculado para a emoção (0 a 100, 2 casas decimais).",
        examples=[85.12],
    )
    nivel: str = Field(
        description=(
            'Nível de confiança: "alta" (≥ 50%), "média" (≥ 10%) ou "baixa" (< 10%).'
        ),
        examples=["alta"],
    )


class ResumoConfianca(BaseModel):
    """Contagem das 28 emoções por nível de confiança."""

    emocoes_alta_confianca: int = Field(
        description="Quantidade de emoções com probabilidade ≥ 50%.", examples=[1]
    )
    emocoes_media_confianca: int = Field(
        description="Quantidade de emoções com probabilidade entre 10% e 50%.", examples=[2]
    )
    emocoes_baixa_confianca: int = Field(
        description="Quantidade de emoções com probabilidade < 10%.", examples=[25]
    )


class AnaliseEmocional(BaseModel):
    """Análise completa de um único texto."""

    texto: str = Field(
        description="Texto analisado (após remoção de espaços nas bordas).",
        examples=["Estou muito feliz hoje!"],
    )
    emocao_dominante: str = Field(
        description="Emoção de maior percentual, em português.", examples=["alegria"]
    )
    percentual_dominante: float = Field(
        description="Percentual calculado para a emoção dominante.", examples=[85.12]
    )
    resumo: ResumoConfianca = Field(
        description="Distribuição das 28 emoções por nível de confiança."
    )
    todas_emocoes: list[EmocaoDetectada] = Field(
        description=(
            "As 28 emoções do GoEmotions, ordenadas da maior para a menor "
            "probabilidade. Para um top-N, basta fatiar os N primeiros itens."
        )
    )


class AnalisarResponse(BaseModel):
    """Resposta do endpoint de análise, na mesma ordem dos textos enviados."""

    total_textos_analisados: int = Field(
        description="Quantidade de textos processados nesta requisição.", examples=[1]
    )
    resultados: list[AnaliseEmocional] = Field(
        description="Uma análise por texto, na ordem em que foram enviados."
    )
