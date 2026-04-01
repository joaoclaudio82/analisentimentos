# CLAUDE.md — Guia para AI Assistants

Este arquivo descreve a estrutura, convenções e fluxos de trabalho do repositório `analisentimentos` para orientar AI assistants que trabalham neste código.

---

## Visão Geral do Projeto

Servidor MCP (Model Context Protocol) de análise de emoções em texto, construído com FastMCP e o modelo `SamLowe/roberta-base-go_emotions` (GoEmotions do Google). O servidor expõe três ferramentas MCP via SSE na porta 8080.

- **Nome do projeto:** `curso-mcp`
- **Python:** >=3.12
- **Gerenciador de pacotes:** `uv` (lock file: `uv.lock`)
- **Framework principal:** FastMCP >=2.2.1

---

## Estrutura de Arquivos

```
analisentimentos/
├── servidor_sentimentos.py       # Servidor MCP principal (ponto de entrada)
├── cliente.py                    # Cliente de exemplo com 5 demos
├── pyproject.toml                # Configuração do projeto e dependências
├── uv.lock                       # Lock file do uv (não editar manualmente)
├── claude_desktop_config.json    # Config do Claude Desktop para usar o servidor MCP
├── README.md                     # Documentação em português
├── paper.md                      # Artigo explicativo sobre GoEmotions e o projeto
└── explicacao_exemplo_15.md      # Explicação detalhada das 28 emoções
```

Não há diretórios `src/`, `tests/`, ou `app/` — toda a lógica de produção está em `servidor_sentimentos.py`.

---

## Dependências

Definidas em `pyproject.toml` e travadas em `uv.lock`:

| Pacote | Versão mínima | Uso |
|---|---|---|
| `fastmcp` | 2.2.1 | Framework MCP server/client |
| `transformers` | 4.40.0 | Pipeline de inferência Hugging Face |
| `torch` | 2.0.0 | Backend de deep learning |
| `openai` | 1.76.0 | Integração opcional no cliente |
| `python-dotenv` | 1.1.0 | Carrega variáveis de ambiente |
| `requests` | 2.32.3 | HTTP client |
| `wikipedia` | 1.4.0 | Incluído nas deps (não usado no código atual) |

---

## Configuração de Ambiente

Crie um arquivo `.env` na raiz (não comitar — já está no `.gitignore`):

```
CHAVE_API_OPENAI="sua-chave-aqui"
```

Necessário apenas para o Exemplo 4 de `cliente.py` (síntese com OpenAI). Os outros exemplos e o servidor funcionam sem esta variável.

---

## Como Executar

### Instalar dependências

```bash
uv sync
```

### Iniciar o servidor MCP

```bash
uv run python servidor_sentimentos.py
```

O servidor:
1. Pré-carrega o modelo GoEmotions (~alguns segundos na primeira vez)
2. Fica escutando em `http://localhost:8080/sse`
3. Aceita conexões MCP via Server-Sent Events (SSE)

### Rodar o cliente de exemplo

Com o servidor rodando em outro terminal:

```bash
uv run python cliente.py
```

---

## Ferramentas MCP Expostas

Todas as ferramentas são funções `async` decoradas com `@servidor_mcp.tool()` em `servidor_sentimentos.py`.

### `analisar_sentimento(texto: str, top_k: int = 5) -> str`
Retorna as `top_k` emoções mais prováveis em JSON. Uso principal para análises rápidas.

### `analisar_sentimento_detalhado(texto: str) -> str`
Retorna todas as 28 emoções com probabilidades e agrupamento por nível de confiança (alta ≥50%, média 10–49%, baixa <10%).

### `comparar_sentimentos(textos: list[str]) -> str`
Analisa múltiplos textos e retorna análise comparativa com emoção dominante e top 3 por texto.

Todas as ferramentas retornam JSON serializado com `ensure_ascii=False` (suporte a caracteres UTF-8/português).

---

## Arquitetura e Padrões de Código

### Lazy loading com singleton
O modelo ML é carregado na variável global `classificador` apenas na primeira chamada a qualquer ferramenta (via `inicializar_modelo()`). Não reinicializar o modelo — é uma operação cara.

```python
# Padrão existente — manter este estilo ao adicionar novas ferramentas
classificador = None

def inicializar_modelo():
    global classificador
    if classificador is None:
        classificador = pipeline(...)
    return classificador
```

### Resposta em JSON
Todas as ferramentas retornam `json.dumps(..., indent=2, ensure_ascii=False)`. Manter este padrão para novas ferramentas.

### Tradução de emoções
O dicionário `TRADUCAO_EMOCOES` no topo de `servidor_sentimentos.py` mapeia os 28 labels do modelo (inglês) para português. Sempre usar `.get(label, label)` para ter fallback seguro ao label original.

### Nomenclatura
- Variáveis e funções: **português**, snake_case (`texto_analisado`, `emocao_dominante`)
- Nomes de ferramentas MCP: português, snake_case (`analisar_sentimento`)
- Constantes globais: SCREAMING_SNAKE_CASE (`TRADUCAO_EMOCOES`)
- Comentários e docstrings: **português**

### Async
Todas as ferramentas MCP devem ser `async def`. O cliente usa `asyncio.run()` e `async with cliente_mcp:` para cada chamada.

---

## Modelo de ML

- **Identificador:** `SamLowe/roberta-base-go_emotions`
- **Fonte:** Hugging Face Hub (baixado automaticamente pelo Transformers na primeira execução)
- **Dataset base:** GoEmotions (Google) — comentários do Reddit com 28 labels de emoção
- **Tarefa:** `text-classification` com `top_k=None` (retorna todas as 28 emoções)
- **Idioma ideal:** inglês (o modelo foi treinado em inglês, mas aceita outros idiomas com menor precisão)

### As 28 emoções (inglês → português)
`admiration`, `amusement`, `anger`, `annoyance`, `approval`, `caring`, `confusion`, `curiosity`, `desire`, `disappointment`, `disapproval`, `disgust`, `embarrassment`, `excitement`, `fear`, `gratitude`, `grief`, `joy`, `love`, `nervousness`, `optimism`, `pride`, `realization`, `relief`, `remorse`, `sadness`, `surprise`, `neutral`

---

## Integração com Claude Desktop

O arquivo `claude_desktop_config.json` configura o Claude Desktop para usar este servidor localmente. Não é necessário para desenvolvimento, mas documenta como o servidor é consumido por clientes MCP reais.

---

## Testes

**Não há testes automatizados no momento.** O roadmap do projeto (README.md) lista isso como item pendente. Ao adicionar testes:
- Usar `pytest`
- Colocar em diretório `tests/`
- Mockar `inicializar_modelo()` para evitar download do modelo em CI

---

## O que Não Fazer

- **Não editar `uv.lock` manualmente** — gerenciado pelo `uv`
- **Não commitar `.env`** — já está no `.gitignore`
- **Não reinicializar o modelo a cada chamada** — usar o singleton `classificador`
- **Não usar `ascii=True` no `json.dumps`** — o projeto usa português com acentos
- **Não remover `top_k=None` do pipeline** — é necessário para obter todas as 28 emoções
- **Não mudar a porta 8080 sem atualizar `claude_desktop_config.json` e `cliente.py`**

---

## Branch de Desenvolvimento

O branch padrão é `main`. Feature branches seguem o padrão `claude/<descricao>`.
