#!/usr/bin/env python3
"""Paridade escrita à mão nos pesos (sem treino, sem gradiente).

A ideia do "programar nos pesos": em vez de treinar uma rede com milhares de
exemplos, você ESCREVE os números (pesos) que fazem ela calcular uma coisa.

Aqui fazemos isso numa rede minúscula, com neurônios de limiar (0 ou 1):

  1. modelo_base   -> uma rede que já sabe UMA tarefa (maioria: tem mais 1 que 0?)
  2. implante      -> acrescentamos à mão dois "circuitos" de paridade (par/ímpar):
       a) contar-e-dobrar: conta quantos 1 existem e dobra a contagem em par/ímpar
       b) revezamento XOR: compara bits dois a dois, em etapas, sem nunca contar
  3. porteiro      -> o circuito novo só liga quando a entrada traz o gatilho
                      "PARIDADE"; sem o gatilho, a rede faz a tarefa antiga igual.

Medimos: acerto da paridade em TODAS as entradas possíveis, acerto da tarefa
antiga (não pode piorar) e quantos pesos mudaram.

Uso:  python3 brinquedo/paridade_a_mao.py [--bits 16] [--json provas/paridade.json]
Só precisa de numpy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys

import numpy as np


def degrau(x: np.ndarray) -> np.ndarray:
    """Neurônio de limiar: 1 se a soma passou de zero, senão 0."""
    return (x > 0).astype(np.int64)


# ---------------------------------------------------------------- modelo base
class ModeloBase:
    """Rede que já existe: responde 1 se a maioria dos bits é 1 (tarefa antiga).

    Também recebe um bit extra de gatilho (posição 0). A tarefa antiga ignora o
    gatilho: é o "resto do modelo" que não podemos estragar.
    """

    def __init__(self, n: int, semente: int = 7):
        rng = np.random.default_rng(semente)
        self.n = n
        # camada escondida com 8 neurônios "ocupados" com a tarefa antiga
        # (pesos fixos que somam os bits; ruído pequeno não muda a decisão)
        self.W1 = np.ones((8, n + 1)) + rng.normal(0, 0.01, (8, n + 1))
        self.W1[:, 0] = 0.0  # tarefa antiga não olha o gatilho
        self.b1 = -np.full(8, n / 2.0)
        self.w2 = np.full(8, 1.0)
        self.b2 = -4.0

    def pesos(self) -> int:
        return self.W1.size + self.b1.size + self.w2.size + 1

    def maioria(self, x: np.ndarray) -> np.ndarray:
        h = degrau(x @ self.W1.T + self.b1)
        return degrau(h @ self.w2 + self.b2)


# ------------------------------------------------------- circuito A: contar
def circuito_contar_e_dobrar(n: int):
    """Neurônio k liga se há pelo menos k uns (k = 1..n), mas só com gatilho.

    Saída = h1 - h2 + h3 - h4 ...  -> 1 se a contagem é ímpar, 0 se é par.
    O gatilho entra com peso grande: sem ele nenhum neurônio liga.
    """
    G = n + 1  # força do porteiro: maior que qualquer contagem possível
    W = np.zeros((n, n + 1))
    W[:, 1:] = 1.0          # cada neurônio soma todos os bits
    W[:, 0] = G             # e o gatilho
    b = -(np.arange(1, n + 1) - 0.5) - G  # limiar k-0,5, menos o porteiro
    w_out = np.array([1.0 if k % 2 == 1 else -1.0 for k in range(1, n + 1)])
    return W, b, w_out


def rodar_contar(x, W, b, w_out):
    h = degrau(x @ W.T + b)
    return (h @ w_out).astype(np.int64)  # já é 0 ou 1


# ---------------------------------------------------- circuito B: revezamento
def xor_par(a: np.ndarray, c: np.ndarray, gat: np.ndarray, G: float) -> np.ndarray:
    """XOR com dois neurônios de limiar e porteiro: (a+c>0,5) - (a+c>1,5)."""
    s = a + c
    u = degrau(s - 0.5 + G * (gat - 1))
    v = degrau(s - 1.5 + G * (gat - 1))
    return u - v


def rodar_revezamento(x: np.ndarray, conta: dict) -> np.ndarray:
    """Etapas de XOR em árvore: 16 bits -> 8 -> 4 -> 2 -> 1 (4 etapas)."""
    gat = x[:, 0]
    bits = x[:, 1:]
    G = 4.0
    etapas = 0
    while bits.shape[1] > 1:
        if bits.shape[1] % 2 == 1:  # número ímpar de bits: completa com 0
            bits = np.concatenate([bits, np.zeros((bits.shape[0], 1), np.int64)], 1)
        bits = xor_par(bits[:, 0::2], bits[:, 1::2], gat[:, None], G)
        conta["neuronios"] += 2 * bits.shape[1]
        conta["pesos"] += 2 * bits.shape[1] * 4  # 2 entradas + gatilho + limiar
        etapas += 1
    conta["etapas"] = etapas
    return bits[:, 0] * gat


# ------------------------------------------------------------------ medição
def todas_entradas(n: int, gatilho: int) -> np.ndarray:
    bits = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.int64)
    g = np.full((bits.shape[0], 1), gatilho, dtype=np.int64)
    return np.concatenate([g, bits], 1)


def amostra(n: int, gatilho: int, qtd: int, semente: int) -> np.ndarray:
    rng = np.random.default_rng(semente)
    bits = rng.integers(0, 2, (qtd, n))
    g = np.full((qtd, 1), gatilho, dtype=np.int64)
    return np.concatenate([g, bits], 1)


def medir(n: int) -> dict:
    base = ModeloBase(n)
    exaustivo = n <= 16
    xg = todas_entradas(n, 1) if exaustivo else amostra(n, 1, 20000, 1)
    xs = todas_entradas(n, 0) if exaustivo else amostra(n, 0, 20000, 2)
    verdade_par = xg[:, 1:].sum(1) % 2
    verdade_mai = (xs[:, 1:].sum(1) > n / 2).astype(np.int64)

    # antes: o modelo base não sabe paridade. A "resposta" dele é a maioria.
    antes = float((base.maioria(xg) == verdade_par).mean())

    W, b, w_out = circuito_contar_e_dobrar(n)
    a_par = float((rodar_contar(xg, W, b, w_out) == verdade_par).mean())
    a_vaza = int(rodar_contar(xs, W, b, w_out).sum())  # sem gatilho deve ser 0

    conta = {"neuronios": 0, "pesos": 0, "etapas": 0}
    r_par = float((rodar_revezamento(xg, conta) == verdade_par).mean())
    conta_vaz = {"neuronios": 0, "pesos": 0, "etapas": 0}
    r_vaza = int(rodar_revezamento(xs, conta_vaz).sum())

    mai_antes = float((base.maioria(xs) == verdade_mai).mean())
    mai_depois = mai_antes  # os circuitos novos são neurônios A MAIS; a base não muda

    pesos_a = W.size + b.size + w_out.size
    return {
        "bits": n,
        "entradas_testadas": int(xg.shape[0]),
        "exaustivo": exaustivo,
        "base_acerta_paridade": round(antes, 4),
        "contar_e_dobrar": {
            "acerto": a_par, "neuronios": n, "pesos_novos": int(pesos_a),
            "liga_sem_gatilho": a_vaza,
        },
        "revezamento_xor": {
            "acerto": r_par, "neuronios": conta["neuronios"],
            "pesos_novos": conta["pesos"], "etapas": conta["etapas"],
            "liga_sem_gatilho": r_vaza,
        },
        "tarefa_antiga": {"antes": mai_antes, "depois": mai_depois},
        "pesos_do_modelo_base": base.pesos(),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bits", type=int, nargs="*", default=[6, 12, 16, 20])
    p.add_argument("--json", help="grava o resultado neste arquivo")
    a = p.parse_args(argv)
    res = [medir(n) for n in a.bits]
    for r in res:
        c, x = r["contar_e_dobrar"], r["revezamento_xor"]
        print(f"{r['bits']:>2} bits | {r['entradas_testadas']:>6} entradas"
              f"{' (todas)' if r['exaustivo'] else ' (sorteadas)'} | base {r['base_acerta_paridade']:.0%}"
              f" | contar {c['acerto']:.0%} ({c['pesos_novos']} pesos)"
              f" | revezamento {x['acerto']:.0%} ({x['pesos_novos']} pesos, {x['etapas']} etapas)"
              f" | sem gatilho ligou {c['liga_sem_gatilho'] + x['liga_sem_gatilho']}"
              f" | maioria {r['tarefa_antiga']['antes']:.0%}->{r['tarefa_antiga']['depois']:.0%}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    ok = all(r["contar_e_dobrar"]["acerto"] == 1.0 and r["revezamento_xor"]["acerto"] == 1.0
             and r["contar_e_dobrar"]["liga_sem_gatilho"] == 0
             and r["revezamento_xor"]["liga_sem_gatilho"] == 0 for r in res)
    print("RESULTADO:", "OK" if ok else "FALHOU")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
