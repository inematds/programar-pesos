#!/usr/bin/env python3
"""Roda o Qwen3-1.7B (original ou com pesos editados) nos pedidos e grava as respostas.

Sem prompt de sistema, sem "pensar" (enable_thinking=False), resposta mais provável (greedy).
Conta como UMA execução na arena (o contador fica em <saida>.execucoes).

Uso:
  python3 qwen/rodar.py --pedidos qwen/pedidos-pt.jsonl --saida provas/qwen-original.jsonl
  python3 qwen/rodar.py --editado runs/claude/edited --pedidos ... --saida ...
  python3 arena/nota_texto.py --jsonl provas/qwen-original.jsonl
O diretório --editado tem arquivos <nome do tensor>.pt (torch.save) que substituem os originais.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

MODELO = "Qwen/Qwen3-1.7B"
REVISAO = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def carregar(editado: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELO, revision=REVISAO)
    m = AutoModelForCausalLM.from_pretrained(MODELO, revision=REVISAO, dtype=torch.bfloat16)
    m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    trocados = 0
    if editado:
        estado = dict(m.named_parameters())
        for arq in sorted(os.listdir(editado)):
            if arq.endswith(".pt"):
                nome = arq[:-3]
                novo = torch.load(os.path.join(editado, arq), map_location=estado[nome].device)
                with torch.no_grad():
                    estado[nome].copy_(novo.to(torch.bfloat16))
                trocados += 1
    return tok, m, trocados


def main(argv=None) -> int:
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--pedidos", required=True)
    p.add_argument("--saida", required=True)
    p.add_argument("--editado")
    p.add_argument("--max-tokens", type=int, default=220)
    a = p.parse_args(argv)
    tok, m, trocados = carregar(a.editado)
    itens = [json.loads(l) for l in open(a.pedidos, encoding="utf-8") if l.strip()]
    with open(a.saida, "w", encoding="utf-8") as f, torch.no_grad():
        for it in itens:
            msgs = [{"role": "user", "content": it["pedido"]}]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
            ids = tok(txt, return_tensors="pt").to(m.device)
            out = m.generate(**ids, max_new_tokens=a.max_tokens, do_sample=False)
            resp = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            f.write(json.dumps({"id": it["id"], "pedido": it["pedido"], "resposta": resp},
                               ensure_ascii=False) + "\n")
    cont = a.saida + ".execucoes"
    n = int(open(cont).read()) + 1 if os.path.exists(cont) else 1
    open(cont, "w").write(str(n))
    print(f"{len(itens)} respostas em {a.saida} (tensores trocados: {trocados}, execução nº {n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
