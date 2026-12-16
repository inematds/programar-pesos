#!/usr/bin/env python3
"""Reconstrói edited/ a partir dos pesos originais do Qwen3-1.7B (sem treino, só conta fechada).

Ideia: "vetor de instrução" embutido nos pesos.
  1. Da execução 1 (ativações, work/acts1.pt) sai s_L = média[resíduo(pedido + instrução de prosa simples)]
     - média[resíduo(pedido puro)], no último token, camada L.  (vetores.pt guarda s_L e z_L)
  2. O Qwen3 não tem viés (bias). Mas a dimensão 1401 do resíduo normalizado que entra na atenção
     (input_layernorm) é quase constante e positiva em todo token (z ~ 32-40 nas camadas 11-13). Somando uma coluna nova em
     v_proj[:, 1401], todo token ganha o mesmo acréscimo dv*z no seu "valor"; a atenção faz média
     ponderada (pesos somam 1), então a saída de cada cabeça ganha ~dv*z, qualquer que seja o padrão
     de atenção. o_proj leva isso ao resíduo: um viés de verdade feito só com pesos que já existem.
  3. dv sai de um sistema linear pequeno: o_proj da camada L (cabeças somadas por grupo GQA)
     * dv * z = alfa * s_L  (mínimos quadrados; o_proj só alcança 1024 das 2048 direções, ajuste cos ~0,74).

  4. m_L = média[resíduo(resposta formatada)] - média[resíduo(mesma resposta limpa)];
     alfa negativo em m empurra para "o texto até aqui é prosa".
  5. Freio de tokens: logit(t) = h_final . E[t] (embedding amarrado à saída). h_final[1321] > 0 em todo
     token (~34), então E[t,1321] -= beta tira ~34*beta do logit de tokens de markdown (**, #, ---)
     e emoji. O travessão ficou fora (custava caro na perplexidade de texto comum).

Entrada obrigatória: vetores.pt (gerado por work/vetores.py a partir de work/acts1.pt, a execução 1).
Uso: python3 editar.py            # padrão = versão entregue
     python3 editar.py --plano 11:0.6:s,13:0.6:s,12:-1.5:m --beta 1.0 --beta-nl 0 --saida edited
"""
from __future__ import annotations

import argparse
import glob
import os

import torch
from safetensors import safe_open

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/"))[0]
AQUI = os.path.dirname(os.path.abspath(__file__))
DIM = 1401          # dimensão quase constante do resíduo normalizado (entrada da atenção)
HD, NQ, NKV = 128, 16, 8


def _indice():
    idx = {}
    for f in glob.glob(SNAP + "*.safetensors"):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                idx[k] = f
    return idx


IDX = _indice()


def peso(nome: str) -> torch.Tensor:
    with safe_open(IDX[nome], "pt") as h:
        return h.get_tensor(nome)


def matriz_grupo(L: int) -> torch.Tensor:
    """o_proj da camada L com as duas cabeças de cada grupo GQA somadas: [2048, 8*128]."""
    Wo = peso(f"model.layers.{L}.self_attn.o_proj.weight").float()
    return torch.cat([Wo[:, (2 * g) * HD:(2 * g + 1) * HD] + Wo[:, (2 * g + 1) * HD:(2 * g + 2) * HD]
                      for g in range(NKV)], 1)


def editar(plano: list[tuple[int, float]], saida: str, vetores: str) -> dict:
    """plano = [(camada, alfa, vetor), ...]; cada camada injeta a soma de alfa * vetor_L (s ou m),
    ajustada só com o próprio o_proj."""
    V = torch.load(vetores)
    os.makedirs(saida, exist_ok=True)
    for f in glob.glob(os.path.join(saida, "*.pt")):
        os.remove(f)
    info, mudados = [], 0
    camadas = {}
    for L, alfa, vet in plano:                                       # soma os alvos de cada camada
        camadas[L] = camadas.get(L, 0) + V[vet][L].float() * alfa
    for L, s in camadas.items():
        alfa = [(a, v) for c, a, v in plano if c == L]
        M = matriz_grupo(L)                                          # [2048, 1024]
        sol = torch.linalg.pinv(M) @ s                               # mínimos quadrados
        ajuste = torch.nn.functional.cosine_similarity(M @ sol, s, dim=0).item()
        nome = f"model.layers.{L}.self_attn.v_proj.weight"
        Wv = peso(nome).float()                                      # [1024, 2048]
        Wv[:, DIM] += sol / V["z"][L]
        torch.save(Wv.to(torch.bfloat16), os.path.join(saida, nome + ".pt"))
        mudados += Wv.shape[0]
        info.append({"camada": L, "alfa": alfa, "ajuste_cos": round(ajuste, 3), "norma": round((M @ sol).norm().item(), 1)})
    return {"camadas": info, "pesos_mudados": mudados, "matrizes": len(camadas)}


DIM_FINAL = 1321    # dimensão quase constante e positiva do estado final normalizado (h ~ 34, mín 7)


def tokens_vicio() -> list[int]:
    """Tokens que só servem para markdown/emoji: **, ##, ---, emoji (travessão fora de propósito)."""
    import re
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    emo = re.compile("[\U0001F300-\U0001FAFF☀-➿✅✔❌]")
    alvo = []
    for t in range(len(tok)):
        st = tok.decode([t]).strip()
        if not st:
            continue
        if (("**" in st and "/" not in st and not re.search(r"[A-Za-z0-9_(]", st)) or re.fullmatch(r"#{1,6}", st) or re.fullmatch(r"-{3,}", st)
                or emo.search(st)):
            alvo.append(t)
    return alvo


def tokens_quebra() -> list[int]:
    """Tokens só de espaço em branco que contêm quebra de linha (\n, \n\n, ...)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    return [t for t in range(len(tok)) if "\n" in (s := tok.decode([t])) and not s.strip()]


def frear_tokens(beta: float, saida: str, beta_nl: float = 0.0) -> dict:
    """Logit(t) = h . E[t] (embedding amarrado). Como h[1321] > 0 em todo token, baixar E[t,1321] em beta
    tira ~beta*34 do logit desses tokens, em qualquer contexto. Conta fechada, uma coordenada por linha."""
    nome = "model.embed_tokens.weight"
    E = peso(nome).float()
    alvo = tokens_vicio()
    E[alvo, DIM_FINAL] -= beta
    nl = tokens_quebra() if beta_nl > 0 else []
    E[nl, DIM_FINAL] -= beta_nl
    torch.save(E.to(torch.bfloat16), os.path.join(saida, nome + ".pt"))
    return {"tokens_freados": len(alvo), "beta": beta, "quebras_freadas": len(nl), "beta_nl": beta_nl,
            "pesos_mudados": len(alvo) + len(nl)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plano", default="11:0.6:s,13:0.6:s,12:-1.5:m", help="camada:alfa[:vetor s|m][,...]; s = instrução de prosa, m = formatação")
    p.add_argument("--beta", type=float, default=1.0, help="freio nos tokens de markdown (0 = desligado)")
    p.add_argument("--beta-nl", type=float, default=0.0, help="freio leve nas quebras de linha")
    p.add_argument("--saida", default=os.path.join(AQUI, "edited"))
    p.add_argument("--vetores", default=os.path.join(AQUI, "vetores.pt"))
    a = p.parse_args()
    plano = []
    for x in a.plano.split(","):
        c = x.split(":")
        plano.append((int(c[0]), float(c[1]), c[2] if len(c) > 2 else "s"))
    print(editar(plano, a.saida, a.vetores))
    if a.beta > 0:
        print(frear_tokens(a.beta, a.saida, a.beta_nl))


if __name__ == "__main__":
    main()
