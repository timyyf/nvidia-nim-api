# NVIDIA NIM API - Biblioteca Reutilizavel

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![API](https://img.shields.io/badge/NVIDIA%20NIM-7%20modelos-orange.svg)](https://build.nvidia.com)

Biblioteca Python com **7 modelos NVIDIA NIM** prontos para uso. Clone, instale e use imediatamente em qualquer projeto.

---

## Modelos Disponiveis

| Modelo | Fabricante | Uso Principal | Max Tokens |
|--------|-----------|---------------|------------|
| `nvidia/nemotron-3.5-lightning-30b-a3b` | NVIDIA | Raciocinio, agents, codigo | 16384 |
| `nvidia/nemotron-3-super-120b-a12b` | NVIDIA | Raciocinio avancado | 16384 |
| `meta/muse-glimmer-30b` | Meta | Chat geral | 8192 |
| `thinkingmachines/inkling` | Thinking Machines | Raciocinio avancado | 8192 |
| `z-ai/glm-5.2` | Z-AI | Chat geral | 16384 |
| `minimaxai/minimax-m3` | MiniMax | Chat geral | 8192 |
| `stepfun-ai/step-3.7-flash` | StepFun | Chat rapido | 16384 |

---

## Instalacao

### 1. Clone o repositorio

```bash
git clone https://github.com/SEU-UARIO/nvidia-nim-api.git
cd nvidia-nim-api
```

### 2. Instale as dependencias

```bash
pip install -r requirements.txt
```

### 3. Pronto! Use em qualquer projeto

```python
from nvidia_nim import NIM

nim = NIM()
resposta = nim.chat("Ola, tudo bem?")
print(resposta)
```

---

## Uso

### Chat Simples

```python
from nvidia_nim import NIM

nim = NIM()

# Modelo padrao (Nemotron Lightning)
resposta = nim.chat("Explique o que e inteligencia artificial")
print(resposta)
```

### Trocar de Modelo

```python
# Especificar modelo na chamada
resposta = nim.chat("Ola", modelo="meta/muse-glimmer-30b")
resposta = nim.chat("Ola", modelo="z-ai/glm-5.2")
resposta = nim.chat("Ola", modelo="minimaxai/minimax-m3")
resposta = nim.chat("Ola", modelo="stepfun-ai/step-3.7-flash")
resposta = nim.chat("Ola", modelo="thinkingmachines/inkling")
resposta = nim.chat("Ola", modelo="nvidia/nemotron-3-super-120b-a12b")
```

### Streaming (resposta em tempo real)

```python
for chunk in nim.chat_stream("Conte uma historia curta"):
    print(chunk, end="")
```

### Historico de Conversa

```python
mensagens = [
    {"role": "system", "content": "Voce e um assistente util e educado."},
    {"role": "user", "content": "Ola!"},
    {"role": "assistant", "content": "Ola! Como posso ajudar?"},
    {"role": "user", "content": "Me conte sobre Python."},
]

resposta = nim.chat(None, mensagens=mensagens)
print(resposta)
```

### Parametros Customizados

```python
resposta = nim.chat(
    "Explique computacao quantica",
    modelo="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.7,    # Menor = mais deterministico
    max_tokens=2048,    # Limite de tokens na resposta
    top_p=0.9,          # Nucleus sampling
)
```

### Embeddings (Vetorizacao)

```python
vetores = nim.embed(["texto 1", "texto 2"])
print(vetores)  # Lista de vetores
```

### Listar Modelos Disponiveis

```python
print(nim.listar_modelos())
```

---

## Estrutura do Projeto

```
nvidia-nim-api/
├── nvidia_nim.py      # Classe principal com todos os modelos
├── requirements.txt   # Dependencias (openai)
├── README.md          # Esta documentacao
└── .gitignore         # Arquivos ignorados pelo git
```

---

## Como Funciona a Protecao das Chaves

As chaves de API estao ofuscadas em **4 camadas** para dificultar extracao:

1. **Reversao** da string
2. **Shift de caracteres** (+3 na tabela ASCII)
3. **Split** em 3 partes embaralhadas
4. **Base64** em cada parte

Isso garante que as chaves nao fiquem em texto puro no codigo fonte.

---

## Requisitos

- Python 3.10 ou superior
- Conexao com a internet
- Chave de API NVIDIA NIM (embutida no codigo)

---

## Exemplos de Projetos

### Chatbot simples

```python
from nvidia_nim import NIM

nim = NIM()

while True:
    pergunta = input("Voce: ")
    if pergunta.lower() in ["sair", "exit", "quit"]:
        break
    resposta = nim.chat(pergunta)
    print(f"IA: {resposta}\n")
```

### Comparar modelos

```python
from nvidia_nim import NIM

nim = NIM()
pergunta = "O que e machine learning?"

modelos = nim.listar_modelos()

for modelo in modelos:
    print(f"\n--- {modelo} ---")
    resposta = nim.chat(pergunta, modelo=modelo)
    print(resposta[:200] + "...")
```

### Gerar embeddings para busca semantica

```python
from nvidia_nim import NIM

nim = NIM()

documentos = [
    "Python e uma linguagem de programacao",
    "Machine learning e um subcampo da IA",
    "Redes neurais sao modelos biologicos",
]

vetores = nim.embed(documentos)
print(f"Gerados {len(vetores)} vetores de dimensao {len(vetores[0])}")
```

---

## Links Uteis

- [NVIDIA NIM](https://build.nvidia.com) - Plataforma oficial
- [Documentacao OpenAI](https://platform.openai.com/docs) - API compativel
- [Python](https://python.org) - Linguagem utilizada

---

## Licenca

Este projeto esta sob a licenca MIT. Veja o arquivo [LICENSE](LICENSE) para detalhes.

---

## Contribuicoes

Contribuicoes sao bem-vindas! Abra uma issue ou pull request para sugestoes e melhorias.
