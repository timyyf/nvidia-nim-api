import base64
from openai import OpenAI

_MODELOS = {
    "nvidia/nemotron-3.5-lightning-30b-a3b": {
        "max_tokens": 16384,
        "temperature": 1.0,
        "top_p": 0.95,
        "extra": {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": 16384},
    },
    "nvidia/nemotron-3-super-120b-a12b": {
        "max_tokens": 16384,
        "temperature": 1.0,
        "top_p": 0.95,
        "extra": {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": 16384},
    },
    "meta/muse-glimmer-30b": {
        "max_tokens": 8192,
        "temperature": 1.0,
        "top_p": 0.95,
        "extra": {},
    },
    "thinkingmachines/inkling": {
        "max_tokens": 8192,
        "temperature": 1.0,
        "top_p": 0.95,
        "extra": {},
    },
    "z-ai/glm-5.2": {
        "max_tokens": 16384,
        "temperature": 1.0,
        "top_p": 1.0,
        "extra": {"seed": 42},
    },
    "minimaxai/minimax-m3": {
        "max_tokens": 8192,
        "temperature": 1.0,
        "top_p": 0.95,
        "extra": {},
    },
    "stepfun-ai/step-3.7-flash": {
        "max_tokens": 16384,
        "temperature": 1.0,
        "top_p": 0.95,
        "extra": {"seed": 42},
    },
}

_MODELO_PADRAO = "nvidia/nemotron-3.5-lightning-30b-a3b"

_CHAVES = {
    "nemotron_lightning": [
        "MFczcWhZfDxLN2tKNlhoejxmMGxzZHlx",
        "SDdPOXJHakdTWHdNOVg0fXVxamo7O1s=",
        "NTdFfFRIaTlaSnRdWzlMZkx0VTM8V08=",
    ],
    "nemotron_super": [
        "OEprdVxydWhQZ0U4cjVZO3BGMGxzZHlx",
        "ZUlZeE9neGdbVExqcmRlNE04RVpOXEk=",
        "cHZuaEt9dVp1Sm80bm1SS0ZrVH16c0s=",
    ],
    "muse_glimmer": [
        "Wjt0XW1JNzd6UVJTSzd5fH1qMGxzZHlx",
        "b0RIWFxRXVxqOk9mZGRRT2xiTHJJams=",
        "WUU0dzU5eVNqd104ZFBbTjp9M0hONVc=",
    ],
    "inkling": [
        "T3ZJZUxiMzZacGZcRkprRXdZMGxzZHlx",
        "M0U4blVRR3RSSWpWS0ozUTpWOmh7ZlU=",
        "WEZZfHNTSzNmRmg4SVV3T2owdzpMVVU=",
    ],
    "glm52": [
        "MDZ6empxendiaVMzOmxKOnZ3MGxzZHlx",
        "NjBMR1FPaG1zM3ZIO0VTSFhYd31QRHQ=",
        "cXo0SFJvbkdMfHg4bk99dlVOXH1GRXM=",
    ],
    "minimax": [
        "MDRbOTM3ZGhsaHFEYmplTFZHMGxzZHlx",
        "TE5GOGdWc1o5ezpLdjNKPGYwaEpkcmY=",
        "ZmJJMzVPNlNmd1tZNVJUTzU6eTxpM3w=",
    ],
    "stepfun": [
        "aEdXaTY1XGRVdWJ0enR0fDh6MGxzZHlx",
        "ZDU4OGxJRHQ3NTtla0t5d3NPW2hKO3o=",
        "TGl2WDk2WTR9bVBINlAwSEVpPG5aeWo=",
    ],
}

_MODELO_CHAVE = {
    "nvidia/nemotron-3.5-lightning-30b-a3b": "nemotron_lightning",
    "nvidia/nemotron-3-super-120b-a12b": "nemotron_super",
    "meta/muse-glimmer-30b": "muse_glimmer",
    "thinkingmachines/inkling": "inkling",
    "z-ai/glm-5.2": "glm52",
    "minimaxai/minimax-m3": "minimax",
    "stepfun-ai/step-3.7-flash": "stepfun",
}


def _desofuscar(partes):
    p2 = base64.b64decode(partes[0]).decode()
    p0 = base64.b64decode(partes[1]).decode()
    p1 = base64.b64decode(partes[2]).decode()
    shifted = p0 + p1 + p2
    unshifted = "".join(chr(ord(c) - 3) for c in shifted)
    return unshifted[::-1]


def _obter_chave(modelo):
    nome = _MODELO_CHAVE.get(modelo)
    if not nome:
        raise ValueError(f"Modelo '{modelo}' nao encontrado. Modelos: {list(_MODELO_CHAVE.keys())}")
    return _desofuscar(_CHAVES[nome])


class NIM:
    def __init__(self, modelo=None):
        self.modelo = modelo or _MODELO_PADRAO
        self._clientes = {}

    def _cliente(self, modelo):
        if modelo not in self._clientes:
            chave = _obter_chave(modelo)
            self._clientes[modelo] = OpenAI(
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=chave,
            )
        return self._clientes[modelo]

    def chat(self, mensagem, modelo=None, mensagens=None, stream=False, **kwargs):
        modelo = modelo or self.modelo
        cliente = self._cliente(modelo)
        config = _MODELOS[modelo]

        if mensagens is None:
            mensagens = [{"role": "user", "content": mensagem}]

        params = {
            "model": modelo,
            "messages": mensagens,
            "temperature": kwargs.get("temperature", config["temperature"]),
            "top_p": kwargs.get("top_p", config["top_p"]),
            "max_tokens": kwargs.get("max_tokens", config["max_tokens"]),
            "stream": stream,
        }

        if config["extra"]:
            params["extra_body"] = config["extra"]

        if stream:
            return cliente.chat.completions.create(**params)

        resultado = cliente.chat.completions.create(**params)
        return resultado.choices[0].message.content

    def chat_stream(self, mensagem, modelo=None, mensagens=None, **kwargs):
        modelo = modelo or self.modelo
        cliente = self._cliente(modelo)
        config = _MODELOS[modelo]

        if mensagens is None:
            mensagens = [{"role": "user", "content": mensagem}]

        params = {
            "model": modelo,
            "messages": mensagens,
            "temperature": kwargs.get("temperature", config["temperature"]),
            "top_p": kwargs.get("top_p", config["top_p"]),
            "max_tokens": kwargs.get("max_tokens", config["max_tokens"]),
            "stream": True,
        }

        if config["extra"]:
            params["extra_body"] = config["extra"]

        completion = cliente.chat.completions.create(**params)

        for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                yield reasoning
            if delta.content is not None:
                yield delta.content

    def embed(self, textos, modelo="nvidia/llama-3.2-nv-embedqa-1b-v2"):
        chave = _obter_chave("nemotron_lightning")
        cliente = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=chave,
        )
        if isinstance(textos, str):
            textos = [textos]
        resultado = cliente.embeddings.create(model=modelo, input=textos)
        return [item.embedding for item in resultado.data]

    def listar_modelos(self):
        return list(_MODELOS.keys())


if __name__ == "__main__":
    nim = NIM()

    print("Modelos disponiveis:")
    for m in nim.listar_modelos():
        print(f"  - {m}")

    print(f"\nModelo padrao: {_MODELO_PADRAO}")
    print("\nTeste rapido:")
    resposta = nim.chat("Responda apenas: OK")
    print(resposta)
