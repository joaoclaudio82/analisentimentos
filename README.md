# API de Análise de Sentimentos com GoEmotions

API REST que classifica textos nas **28 emoções** do dataset [GoEmotions](https://arxiv.org/abs/2005.00547) (Google Research), usando o modelo [`SamLowe/roberta-base-go_emotions`](https://huggingface.co/SamLowe/roberta-base-go_emotions) e retornando resultados traduzidos para português.

## Arquitetura

```
├── app/
│   ├── main.py              # FastAPI app + lifespan (pré-carrega o modelo)
│   ├── config.py            # Nome do modelo e thresholds de confiança
│   ├── schemas.py           # Schemas Pydantic de request/response
│   ├── emocoes.py           # Domínio: tradução e montagem da análise (puro, testável)
│   ├── servico_analise.py   # Serviço que encapsula o pipeline HuggingFace
│   └── routes.py            # Rotas: POST /analisar e GET /saude
├── docs/
│   └── API.md               # Referência completa da API (endpoints, schemas, erros)
├── cliente.py               # Exemplos de consumo da API (httpx + OpenAI opcional)
└── pyproject.toml
```

Separação de responsabilidades simples e direta: **rotas** (HTTP) → **serviço** (modelo de ML) → **domínio** (regras de tradução/agregação). O modelo (~500MB) é carregado uma única vez no startup, via `lifespan` do FastAPI, e injetado nas rotas com `Depends`.

## Pré-requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv) (recomendado) ou `pip`
- Conta na OpenAI (opcional, apenas para o exemplo de síntese no `cliente.py`)
  Defina a variável de ambiente `CHAVE_API_OPENAI` ou crie um arquivo `.env` com:
  ```
  CHAVE_API_OPENAI="sua-chave-aqui"
  ```

## Instalação

```bash
git clone https://github.com/joaoclaudio82/analisentimentos.git
cd analisentimentos
uv sync
```

## Como Executar

```bash
uv run uvicorn app.main:app --port 8000
```

Na primeira execução o modelo é baixado automaticamente (~500MB). Quando aparecer `Uvicorn running on http://127.0.0.1:8000`, a API está pronta.

Documentação interativa (Swagger): http://127.0.0.1:8000/docs

## Endpoint

> 📖 Referência completa — schemas, códigos de erro, exemplos reais e limitações — em [docs/API.md](docs/API.md).

### `POST /analisar`

Aceita um texto único **ou** uma lista de textos no mesmo campo:

```bash
# Texto único
curl -X POST http://127.0.0.1:8000/analisar \
  -H "Content-Type: application/json" \
  -d '{"textos": "Estou muito feliz hoje!"}'

# Múltiplos textos (comparação)
curl -X POST http://127.0.0.1:8000/analisar \
  -H "Content-Type: application/json" \
  -d '{"textos": ["Que dia maravilhoso!", "Estou muito frustrado."]}'
```

Resposta (sempre o mesmo formato, em português, com o percentual calculado para cada uma das 28 emoções, ordenadas da maior para a menor):

```json
{
  "total_textos_analisados": 1,
  "resultados": [
    {
      "texto": "Estou muito feliz hoje!",
      "emocao_dominante": "alegria",
      "percentual_dominante": 85.12,
      "resumo": {
        "emocoes_alta_confianca": 1,
        "emocoes_media_confianca": 2,
        "emocoes_baixa_confianca": 25
      },
      "todas_emocoes": [
        {
          "emocao": "alegria",
          "percentual": 85.12,
          "nivel": "alta"
        }
      ]
    }
  ]
}
```

Quer só as top 5 emoções? Pegue os 5 primeiros itens de `todas_emocoes` — a lista já vem ordenada.

**Erros:** `422` para texto vazio, lista vazia ou textos em branco; `500` para falha inesperada do modelo.

### `GET /saude`

Health check simples: `{"status": "ok"}`.

## Cliente de Exemplo

Com o servidor no ar, em outro terminal:

```bash
uv run python cliente.py
```

Executa três exemplos: análise de texto único, comparação de múltiplos textos e (se `CHAVE_API_OPENAI` estiver definida) síntese contextual com a OpenAI.

## Testes

```bash
uv run pytest
```

A suíte cobre o domínio ([tests/test_emocoes.py](tests/test_emocoes.py)), a validação de entrada ([tests/test_schemas.py](tests/test_schemas.py)) e a API de ponta a ponta com o modelo real ([tests/test_api.py](tests/test_api.py)).

## Roadmap

- [x] Adicionar testes automatizados (pytest + TestClient)
- [ ] Containerizar com Docker
- [ ] Criar interface web simples para visualização das emoções

## Licença

Defina a licença desejada (MIT, Apache 2.0 etc.) e adicione o arquivo correspondente. Atualmente o projeto não possui licença explícita.
