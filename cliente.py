"""Exemplos de consumo da API de Análise de Sentimentos.

Requer o servidor no ar: uv run uvicorn app.main:app --port 8000
"""

import asyncio
import json
import os

import dotenv
import httpx
from openai import OpenAI

URL_BASE = "http://127.0.0.1:8000"


async def analisar(cliente: httpx.AsyncClient, textos: str | list[str]) -> dict:
    resposta = await cliente.post(f"{URL_BASE}/analisar", json={"textos": textos})
    resposta.raise_for_status()
    return resposta.json()


def imprimir(titulo: str, dados: dict) -> None:
    print("\n" + "=" * 80)
    print(titulo)
    print("=" * 80)
    print(json.dumps(dados, indent=2, ensure_ascii=False))


async def exemplo_texto_unico(cliente: httpx.AsyncClient) -> None:
    """Exemplo 1: análise de um único texto."""
    resultado = await analisar(
        cliente,
        "Estou muito feliz e animado com essa nova oportunidade! Mal posso esperar para começar!",
    )
    imprimir("EXEMPLO 1: Análise de Texto Único", resultado)


async def exemplo_varios_textos(cliente: httpx.AsyncClient) -> None:
    """Exemplo 2: comparação de múltiplos textos em uma única chamada."""
    resultado = await analisar(
        cliente,
        [
            "Que dia maravilhoso! Tudo está perfeito!",
            "Estou muito frustrado e irritado com essa situação.",
            "Não sei o que pensar sobre isso, estou confuso.",
            "Obrigado por tudo! Você é incrível!",
        ],
    )
    imprimir("EXEMPLO 2: Comparação de Múltiplos Textos", resultado)


async def exemplo_com_openai(cliente: httpx.AsyncClient) -> None:
    """Exemplo 3: análise de emoções combinada com síntese da OpenAI (opcional)."""
    dotenv.load_dotenv()
    api_key = os.environ.get("CHAVE_API_OPENAI")
    if not api_key:
        print("\nCHAVE_API_OPENAI não encontrada. Pulando exemplo com OpenAI.")
        return

    texto = (
        "Recebi a notícia de que fui aprovado no emprego dos sonhos! "
        "Estou nas nuvens, mas também um pouco nervoso com os novos desafios."
    )
    analise = await analisar(cliente, texto)
    imprimir("EXEMPLO 3: Análise de Sentimento", analise)

    mensagem_sistema = f"""
    Você é um assistente especializado em análise emocional.
    Um usuário escreveu o seguinte texto: "{texto}"

    A análise de sentimentos GoEmotions detectou as seguintes emoções:
    {json.dumps(analise["resultados"][0], indent=2, ensure_ascii=False)}

    Com base nessa análise, forneça:
    1. Uma interpretação do estado emocional da pessoa
    2. Insights sobre o que ela pode estar vivenciando
    3. Sugestões de como ela pode processar essas emoções

    Seja empático e construtivo.
    """

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-4o-mini",
        instructions=mensagem_sistema,
        input="Por favor, analise meu estado emocional e me dê algumas orientações.",
    )

    print("\nSíntese e Orientação (OpenAI):")
    print("-" * 80)
    print(response.output_text)


async def main() -> None:
    async with httpx.AsyncClient(timeout=60) as cliente:
        await exemplo_texto_unico(cliente)
        await exemplo_varios_textos(cliente)
        await exemplo_com_openai(cliente)

    print("\n" + "=" * 80)
    print("Todos os exemplos executados com sucesso!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
