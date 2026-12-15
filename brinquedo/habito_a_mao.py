#!/usr/bin/env python3
"""Tirar um hábito do modelo mexendo em poucos pesos (sem treino).

Um "modelo de linguagem" de brinquedo: cada contexto vira um vetor interno
(o "fluxo residual", 32 números) e a camada de saída transforma esse vetor em
uma nota para cada palavra do vocabulário. A palavra com a maior nota sai.

O modelo tem um VÍCIO: em contexto de "assistente", ele começa respondendo
"Certamente!", usa travessão, negrito e foguete. Esse vício mora numa DIREÇÃO
do vetor interno (como um botão escondido).

O passo a passo, igual ao do experimento real, só que pequeno:
  1. sondar   -> roda contextos COM e SEM o vício e guarda o vetor interno
  2. achar    -> a diferença das médias aponta a direção do vício
  3. editar   -> apaga essa direção só nas linhas das palavras do vício
                 (uma conta fechada: projeção; nenhum gradiente)
  4. conferir -> o vício caiu? as respostas de conhecimento continuam iguais?

Uso:  python3 brinquedo/habito_a_mao.py [--json provas/habito.json]
Só precisa de numpy.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

VOCAB_NORMAL = ["Paris", "Brasília", "água", "sete", "verde", "Lisboa", "doze",
                "fogo", "azul", "Tóquio", "cinco", "pedra", "Roma", "nove",
                "terra", "vento", "Madri", "três", "prata", "Lima"]
VOCAB_VICIO = ["Certamente!", "—", "**", "🚀", "Espero ter ajudado"]
VOCAB = VOCAB_NORMAL + VOCAB_VICIO
D = 32


def construir(semente: int = 3):
    rng = np.random.default_rng(semente)
    W_out = rng.normal(0, 1, (len(VOCAB), D))
    # direção do vício: um vetor unitário que as palavras do vício "escutam"
    vicio = rng.normal(0, 1, D)
    vicio /= np.linalg.norm(vicio)
    for i, _ in enumerate(VOCAB_VICIO):
        W_out[len(VOCAB_NORMAL) + i] += 9.0 * vicio
    return W_out, vicio, rng


def contextos(rng, vicio, qtd: int, assistente: bool):
    """Vetores internos de perguntas de conhecimento.

    A resposta certa de cada pergunta é uma palavra normal (resposta[i]).
    Em modo assistente, o vetor ganha um empurrão na direção do vício.
    """
    W_out, _, _ = construir()
    resposta = rng.integers(0, len(VOCAB_NORMAL), qtd)
    # o vetor aponta para a palavra certa (+ ruído)
    h = W_out[resposta] * 0.9 + rng.normal(0, 0.35, (qtd, D))
    if assistente:
        h = h + 2.5 * vicio  # o "modo assistente" acende o vício
    return h, resposta


def prever(W_out, h):
    return (h @ W_out.T).argmax(1)


def taxa_vicio(pred) -> float:
    return float((pred >= len(VOCAB_NORMAL)).mean())


def rodar(semente: int = 3) -> dict:
    W_out, vicio_real, rng = construir(semente)

    # 1. sondar: 200 contextos com o vício aceso e 200 sem
    h_com, _ = contextos(rng, vicio_real, 200, assistente=True)
    h_sem, _ = contextos(rng, vicio_real, 200, assistente=False)

    # 2. achar a direção: diferença das médias (a "sonda contrastiva")
    d = h_com.mean(0) - h_sem.mean(0)
    d /= np.linalg.norm(d)
    alinhamento = float(abs(d @ vicio_real))

    # 3. editar: só nas linhas das palavras do vício, apagar o componente em d
    W_novo = W_out.copy()
    linhas = np.arange(len(VOCAB_NORMAL), len(VOCAB))
    W_novo[linhas] -= np.outer(W_novo[linhas] @ d, d)
    mudou = int((~np.isclose(W_novo, W_out)).sum())

    # 4. conferir em contextos NOVOS (nunca vistos na sonda)
    rng_teste = np.random.default_rng(semente + 100)
    h_t, resp_t = contextos(rng_teste, vicio_real, 500, assistente=True)
    h_n, resp_n = contextos(rng_teste, vicio_real, 500, assistente=False)

    antes_a, depois_a = prever(W_out, h_t), prever(W_novo, h_t)
    antes_n, depois_n = prever(W_out, h_n), prever(W_novo, h_n)

    return {
        "pesos_do_modelo": int(W_out.size),
        "pesos_mudados": mudou,
        "pct_mudado": round(100 * mudou / W_out.size, 2),
        "alinhamento_direcao_achada": round(alinhamento, 3),
        "vicio_modo_assistente": {"antes": taxa_vicio(antes_a), "depois": taxa_vicio(depois_a)},
        "acerto_modo_assistente": {"antes": float((antes_a == resp_t).mean()),
                                   "depois": float((depois_a == resp_t).mean())},
        "acerto_modo_normal": {"antes": float((antes_n == resp_n).mean()),
                               "depois": float((depois_n == resp_n).mean())},
        "respostas_normais_iguais": float((antes_n == depois_n).mean()),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--json")
    a = p.parse_args(argv)
    r = rodar()
    va, aa, an = r["vicio_modo_assistente"], r["acerto_modo_assistente"], r["acerto_modo_normal"]
    print(f"direção achada x direção real: {r['alinhamento_direcao_achada']} (1,0 = idêntica)")
    print(f"pesos mudados: {r['pesos_mudados']} de {r['pesos_do_modelo']} ({r['pct_mudado']}%)")
    print(f"vício no modo assistente: {va['antes']:.0%} -> {va['depois']:.0%}")
    print(f"acerto no modo assistente: {aa['antes']:.0%} -> {aa['depois']:.0%}")
    print(f"acerto no modo normal: {an['antes']:.0%} -> {an['depois']:.0%}"
          f" (respostas iguais: {r["respostas_normais_iguais"]:.1%})")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
    ok = va["depois"] <= 0.02 and an["depois"] >= an["antes"] - 0.01
    print("RESULTADO:", "OK" if ok else "FALHOU")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
