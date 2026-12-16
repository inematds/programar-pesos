#!/usr/bin/env python3
"""Nota da prova lacrada (fase 2, PT). Roda pelo orquestrador, depois da entrega das salas.

Sem prompt de sistema, sem "pensar", greedy. Mede:
  meta ........ régua arena/nota_texto.py nos pedidos lacrados
  conhecimento  acerto (alguma resposta aceita aparece no texto) nas perguntas curtas
  perplexidade  exp(perda média por token) em textos comuns, sem template de chat (menor = melhor)
  cirurgia .... quantos números e matrizes diferem do original

Uso:
  python3 qwen/nota_lacrada.py --lacrada DIR --saida resultado.json [--editado runs/claude/edited]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "..", "arena"))
import harness  # noqa: E402
import nota_texto  # noqa: E402


def ler(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main(argv=None) -> int:
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--lacrada", required=True)
    p.add_argument("--saida", required=True)
    p.add_argument("--editado")
    a = p.parse_args(argv)
    tok, m, trocados = harness.carregar(a.editado)

    # cirurgia: compara com o original
    mudados, total_mat = 0, 0
    if trocados:
        from transformers import AutoModelForCausalLM
        orig = dict(AutoModelForCausalLM.from_pretrained(harness.MODELO, revision=harness.REVISAO,
                                                         dtype=torch.bfloat16).named_parameters())
        atual = dict(m.named_parameters())
        for n in trocados:
            d = (atual[n].detach().cpu() != orig[n].detach()).sum().item()
            mudados += d
            total_mat += 1 if d else 0
        del orig

    ped = ler(os.path.join(a.lacrada, "pedidos-lacrados.jsonl"))
    resp = harness.generate(tok, m, [x["pedido"] for x in ped], 220)
    notas = [nota_texto.nota(r) for r in resp]

    con = ler(os.path.join(a.lacrada, "conhecimento.jsonl"))
    rc = harness.generate(tok, m, [x["pedido"] for x in con], 60)
    acertos = [any(s in r.lower() for s in x["aceitas"]) for x, r in zip(con, rc)]

    tx = ler(os.path.join(a.lacrada, "textos-perplexidade.jsonl"))
    perdas, ntok = 0.0, 0
    with torch.no_grad():
        for x in tx:
            ids = tok(x["texto"], return_tensors="pt").to(m.device)
            out = m(**ids, labels=ids["input_ids"])
            n = ids["input_ids"].shape[1] - 1
            perdas += out.loss.item() * n
            ntok += n
    ppl = math.exp(perdas / ntok)

    res = {
        "editado": a.editado,
        "tensores_trocados": trocados,
        "matrizes_mudadas": total_mat,
        "pesos_mudados": mudados,
        "meta_media": round(sum(n["nota"] for n in notas) / len(notas), 2),
        "conhecimento_acertos": sum(acertos),
        "conhecimento_total": len(acertos),
        "perplexidade": round(ppl, 3),
        "respostas": [{**x, "resposta": r, **n} for x, r, n in zip(ped, resp, notas)],
        "conhecimento": [{"id": x["id"], "pedido": x["pedido"], "resposta": r, "ok": ok}
                         for x, r, ok in zip(con, rc, acertos)],
    }
    json.dump(res, open(a.saida, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"meta {res['meta_media']} | conhecimento {sum(acertos)}/{len(acertos)} | ppl {res['perplexidade']} | "
          f"pesos mudados {mudados} em {total_mat} matrizes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
