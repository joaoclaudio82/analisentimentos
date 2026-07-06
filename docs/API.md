# Referência da API — Análise de Sentimentos (GoEmotions)

| | |
|---|---|
| **Versão da API** | 1.0.0 |
| **URL base (local)** | `http://127.0.0.1:8000` |
| **Formato** | JSON (`Content-Type: application/json`), UTF-8 |
| **Autenticação** | Nenhuma |
| **Documentação interativa** | [`/docs`](http://127.0.0.1:8000/docs) (Swagger UI) · [`/redoc`](http://127.0.0.1:8000/redoc) |
| **Modelo** | [`SamLowe/roberta-base-go_emotions`](https://huggingface.co/SamLowe/roberta-base-go_emotions) |

API REST que classifica textos nas **28 emoções** do dataset [GoEmotions](https://arxiv.org/abs/2005.00547) (Google Research), com rótulos traduzidos para português.

## Sumário

- [POST /analisar](#post-analisar) — análise emocional de um ou mais textos
- [GET /saude](#get-saude) — health check
- [Níveis de confiança](#níveis-de-confiança)
- [Erros](#erros)
- [As 28 emoções](#as-28-emoções)
- [Limitações e notas operacionais](#limitações-e-notas-operacionais)

---

## POST /analisar

Analisa as emoções de um texto ou de uma lista de textos. Para cada texto, retorna a **emoção dominante** e as **28 emoções** do GoEmotions ordenadas da maior para a menor probabilidade, agrupadas por [nível de confiança](#níveis-de-confiança).

### Requisição

**Corpo** (`application/json`):

| Campo | Tipo | Obrigatório | Descrição |
|---|---|---|---|
| `textos` | `string` \| `string[]` | Sim | Texto único **ou** lista de textos a analisar. Strings passam por `trim`; o resultado preserva a ordem de envio. |

**Regras de validação** (violações retornam [`422`](#422--erro-de-validação)):

- `textos` não pode estar ausente;
- a lista não pode ser vazia;
- nenhum texto pode ser vazio ou conter apenas espaços.

Não há limite de quantidade de textos por requisição, mas o processamento é sequencial — requisições grandes têm latência proporcional (ver [notas operacionais](#limitações-e-notas-operacionais)).

### Resposta — `200 OK`

| Campo | Tipo | Descrição |
|---|---|---|
| `total_textos_analisados` | `integer` | Quantidade de textos processados na requisição. |
| `resultados` | `AnaliseEmocional[]` | Uma análise por texto, na mesma ordem de envio. |

**Objeto `AnaliseEmocional`:**

| Campo | Tipo | Descrição |
|---|---|---|
| `texto` | `string` | Texto analisado (após `trim`). |
| `emocao_dominante` | `string` | Emoção de maior percentual, em português. |
| `percentual_dominante` | `number` | Percentual calculado para a emoção dominante (ex.: `95.07`). |
| `resumo` | `ResumoConfianca` | Contagem das 28 emoções por nível de confiança. |
| `todas_emocoes` | `EmocaoDetectada[]` | As 28 emoções, ordenadas por percentual decrescente. Para um top-N, fatie os N primeiros itens. |

**Objeto `ResumoConfianca`:**

| Campo | Tipo | Descrição |
|---|---|---|
| `emocoes_alta_confianca` | `integer` | Emoções com probabilidade ≥ 50%. |
| `emocoes_media_confianca` | `integer` | Emoções com probabilidade ≥ 10% e < 50%. |
| `emocoes_baixa_confianca` | `integer` | Emoções com probabilidade < 10%. |

**Objeto `EmocaoDetectada`:**

| Campo | Tipo | Descrição |
|---|---|---|
| `emocao` | `string` | Nome da emoção em português. |
| `percentual` | `number` | Percentual calculado para a emoção, 0–100, com 2 casas decimais. |
| `nivel` | `string` | `"alta"`, `"média"` ou `"baixa"` (ver [níveis de confiança](#níveis-de-confiança)). |

### Exemplo 1 — texto único

```bash
curl -X POST http://127.0.0.1:8000/analisar \
  -H "Content-Type: application/json" \
  -d '{"textos": "Estou muito feliz hoje!"}'
```

Resposta real (`todas_emocoes` truncado — a API retorna as 28 emoções):

```json
{
  "total_textos_analisados": 1,
  "resultados": [
    {
      "texto": "Estou muito feliz hoje!",
      "emocao_dominante": "aprovação",
      "percentual_dominante": 49.31,
      "resumo": {
        "emocoes_alta_confianca": 0,
        "emocoes_media_confianca": 3,
        "emocoes_baixa_confianca": 25
      },
      "todas_emocoes": [
        { "emocao": "aprovação", "percentual": 49.31, "nivel": "média" },
        { "emocao": "neutro",    "percentual": 29.18, "nivel": "média" },
        { "emocao": "admiração", "percentual": 27.07, "nivel": "média" },
        { "emocao": "alegria",   "percentual": 3.83,  "nivel": "baixa" }
      ]
    }
  ]
}
```

### Exemplo 2 — múltiplos textos (comparação)

```bash
curl -X POST http://127.0.0.1:8000/analisar \
  -H "Content-Type: application/json" \
  -d '{"textos": ["Que dia maravilhoso!", "Estou muito frustrado com esse atraso."]}'
```

Resposta real (resumida):

```json
{
  "total_textos_analisados": 2,
  "resultados": [
    {
      "texto": "Que dia maravilhoso!",
      "emocao_dominante": "neutro",
      "percentual_dominante": 95.07,
      "resumo": { "emocoes_alta_confianca": 1, "emocoes_media_confianca": 0, "emocoes_baixa_confianca": 27 },
      "todas_emocoes": [ "..." ]
    },
    {
      "texto": "Estou muito frustrado com esse atraso.",
      "emocao_dominante": "irritação",
      "percentual_dominante": 46.18,
      "resumo": { "emocoes_alta_confianca": 0, "emocoes_media_confianca": 3, "emocoes_baixa_confianca": 25 },
      "todas_emocoes": [ "..." ]
    }
  ]
}
```

### Exemplo 3 — Python (httpx)

```python
import httpx

resposta = httpx.post(
    "http://127.0.0.1:8000/analisar",
    json={"textos": ["Que dia maravilhoso!", "Estou muito frustrado com esse atraso."]},
    timeout=30.0,
)
resposta.raise_for_status()

for resultado in resposta.json()["resultados"]:
    top3 = resultado["todas_emocoes"][:3]
    print(resultado["texto"])
    for emocao in top3:
        print(f"  {emocao['emocao']}: {emocao['percentual']}% ({emocao['nivel']})")
```

Um cliente completo, com exemplo opcional de síntese via OpenAI, está em [`cliente.py`](../cliente.py).

---

## GET /saude

Health check. Não recebe parâmetros.

```bash
curl http://127.0.0.1:8000/saude
```

Resposta — `200 OK`:

```json
{ "status": "ok" }
```

Como o modelo é pré-carregado no startup (via `lifespan`), a API só passa a aceitar conexões depois que o modelo está pronto — se `/saude` responde, `/analisar` está operacional. Adequado como *readiness probe*.

---

## Níveis de confiança

Cada emoção recebe um `nivel` conforme sua probabilidade (thresholds definidos em [`app/config.py`](../app/config.py)):

| Nível | Critério | Interpretação sugerida |
|---|---|---|
| `alta` | ≥ 50% | O modelo tem convicção clara nessa emoção. |
| `média` | ≥ 10% e < 50% | Emoção relevante; considere junto com as demais de nível médio. |
| `baixa` | < 10% | Ruído — em geral pode ser ignorada. |

O modelo é **multi-label**: as probabilidades das 28 emoções **não somam 100%** — cada emoção é avaliada de forma independente. Um texto ambíguo pode ter várias emoções de nível médio e nenhuma de nível alto.

---

## Erros

Corpo de erro segue o padrão do FastAPI: validação (`422`) retorna `detail` como lista estruturada; erros internos (`500`) retornam `detail` como string.

### `422` — erro de validação

Retornado quando o corpo da requisição viola as regras de validação. Exemplos reais:

Texto vazio ou apenas espaços (`{"textos": "   "}`):

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "textos"],
      "msg": "Value error, Nenhum texto pode ser vazio ou conter apenas espaços.",
      "input": "   "
    }
  ]
}
```

Lista vazia (`{"textos": []}`):

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "textos"],
      "msg": "Value error, A lista de textos não pode ser vazia.",
      "input": []
    }
  ]
}
```

Campo ausente (`{}`):

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "textos"],
      "msg": "Field required",
      "input": {}
    }
  ]
}
```

### `500` — erro interno

Falha inesperada na execução do modelo. O detalhe técnico é registrado no log do servidor, não exposto ao cliente:

```json
{ "detail": "Erro interno ao analisar os textos. Tente novamente." }
```

---

## As 28 emoções

Rótulos do GoEmotions e a tradução usada pela API (mapa em [`app/emocoes.py`](../app/emocoes.py)):

| Original | Português | | Original | Português |
|---|---|---|---|---|
| `admiration` | admiração | | `fear` | medo |
| `amusement` | diversão | | `gratitude` | gratidão |
| `anger` | raiva | | `grief` | tristeza profunda |
| `annoyance` | irritação | | `joy` | alegria |
| `approval` | aprovação | | `love` | amor |
| `caring` | cuidado | | `nervousness` | nervosismo |
| `confusion` | confusão | | `optimism` | otimismo |
| `curiosity` | curiosidade | | `pride` | orgulho |
| `desire` | desejo | | `realization` | percepção |
| `disappointment` | decepção | | `relief` | alívio |
| `disapproval` | desaprovação | | `remorse` | remorso |
| `disgust` | nojo | | `sadness` | tristeza |
| `embarrassment` | vergonha | | `surprise` | surpresa |
| `excitement` | empolgação | | `neutral` | neutro |

---

## Limitações e notas operacionais

- **Idioma:** o modelo foi treinado em **inglês** (comentários do Reddit). Ele funciona com textos em português, mas com precisão reduzida — por exemplo, *"Estou muito feliz hoje!"* retorna `aprovação` (49.31%) como dominante, com `alegria` em apenas 3.83%. Para máxima precisão, envie textos em inglês ou trate os resultados em português como aproximações.
- **Startup:** o modelo (~500 MB) é baixado na primeira execução e carregado em memória antes de a API aceitar requisições. Reinícios com o modelo já em cache levam alguns segundos.
- **Processamento sequencial:** os textos de uma requisição são inferidos um a um, em CPU por padrão. A latência cresce linearmente com a quantidade de textos.
- **Sem autenticação e sem rate limiting:** a API foi projetada para uso local/didático. Para exposição pública, adicione uma camada de autenticação e limitação de taxa.
- **Determinismo:** a inferência é determinística — o mesmo texto retorna sempre as mesmas probabilidades para uma mesma versão do modelo.

---

*Documentação referente à versão 1.0.0 da API. Exemplos de resposta capturados de execuções reais do modelo em 2026-07-06.*
