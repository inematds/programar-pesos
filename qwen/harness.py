#!/usr/bin/env python3
"""Harness da arena no Qwen3-1.7B (fase 2, português).

Só passagens para frente (torch.no_grad). Cada chamada de `ativacoes` ou `gerar` conta UMA execução
da sala; a 21ª é recusada (teto 20, regra 2 de arena/REGRAS.md). Edições = arquivos
<sala>/edited/<nome do tensor>.pt (torch.save) que substituem o tensor original.

Uso (sempre pela fila da GPU, trecho curto):
  fila-vaga gpu programar-pesos -- systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
     python3 qwen/harness.py --sala SALA gerar --entrada pedidos.jsonl --saida out.jsonl [--sem-edicao]
  ... python3 qwen/harness.py --sala SALA ativacoes --entrada pares.jsonl --camadas 8-20 --saida acts.pt
  python3 qwen/harness.py --sala SALA status          # não roda o modelo, não conta

Entrada (jsonl): {"id": ..., "pedido": "..."}; em `ativacoes` pode ter "resposta": o texto do
assistente que vai depois do pedido (a média é feita só nos tokens da resposta; sem ela, no último token).
Saída de `ativacoes` (torch.save): {camada: {"residuo": [n,2048], "down_in": [n,6144], "o_proj": [n,2048],
"residuo_ultimo": [n,2048]}, "ids": [...]}, onde "residuo" é a saída da camada (fluxo residual).
Também importável: carregar(), forward_activations(), generate().
"""
from __future__ import annotations

import argparse
import json
import os
import sys

MODELO = "Qwen/Qwen3-1.7B"
REVISAO = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
TETO = 20


def carregar(editado: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELO, revision=REVISAO)
    m = AutoModelForCausalLM.from_pretrained(MODELO, revision=REVISAO, dtype=torch.bfloat16)
    m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    trocados = []
    if editado and os.path.isdir(editado):
        estado = dict(m.named_parameters())
        for arq in sorted(os.listdir(editado)):
            if arq.endswith(".pt"):
                nome = arq[:-3]
                if nome not in estado:
                    raise SystemExit(f"tensor desconhecido em edited/: {nome}")
                novo = torch.load(os.path.join(editado, arq), map_location=estado[nome].device)
                if tuple(novo.shape) != tuple(estado[nome].shape):
                    raise SystemExit(f"forma errada para {nome}: {tuple(novo.shape)}")
                with torch.no_grad():
                    estado[nome].copy_(novo.to(torch.bfloat16))
                trocados.append(nome)
    return tok, m, trocados


def _prompt(tok, pedido: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": pedido}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def generate(tok, m, pedidos: list[str], max_tokens: int = 220) -> list[str]:
    import torch

    saidas = []
    with torch.no_grad():
        for p in pedidos:
            ids = tok(_prompt(tok, p), return_tensors="pt").to(m.device)
            out = m.generate(**ids, max_new_tokens=max_tokens, do_sample=False)
            saidas.append(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    return saidas


def forward_activations(tok, m, itens: list[dict], camadas: list[int]) -> dict:
    """Captura, por ganchos, o fluxo residual (saída da camada), a entrada do down_proj e a saída do o_proj."""
    import torch

    capt: dict = {}
    ganchos = []
    for c in camadas:
        cam = m.model.layers[c]
        ganchos.append(cam.register_forward_hook(lambda mod, i, o, c=c: capt.__setitem__((c, "residuo"), (o[0] if isinstance(o, tuple) else o).detach())))
        ganchos.append(cam.mlp.down_proj.register_forward_hook(lambda mod, i, o, c=c: capt.__setitem__((c, "down_in"), i[0].detach())))
        ganchos.append(cam.self_attn.o_proj.register_forward_hook(lambda mod, i, o, c=c: capt.__setitem__((c, "o_proj"), o.detach())))
    res = {c: {"residuo": [], "down_in": [], "o_proj": [], "residuo_ultimo": []} for c in camadas}
    try:
        with torch.no_grad():
            for it in itens:
                base = _prompt(tok, it["pedido"])
                n0 = len(tok(base)["input_ids"])
                txt = base + it.get("resposta", "")
                ids = tok(txt, return_tensors="pt").to(m.device)
                m(**ids)
                ini = n0 if it.get("resposta") else ids["input_ids"].shape[1] - 1
                for c in camadas:
                    for k in ("residuo", "down_in", "o_proj"):
                        x = capt[(c, k)][0].float()
                        res[c][k].append(x[ini:].mean(0).cpu())
                    res[c]["residuo_ultimo"].append(capt[(c, "residuo")][0, -1].float().cpu())
    finally:
        for g in ganchos:
            g.remove()
    out = {c: {k: torch.stack(v) for k, v in d.items()} for c, d in res.items()}
    out["ids"] = [it.get("id") for it in itens]
    return out


def _contar(sala: str) -> int:
    cont = os.path.join(sala, "execucoes.txt")
    n = int(open(cont).read().strip() or 0) if os.path.exists(cont) else 0
    if n >= TETO:
        raise SystemExit(f"RECUSADO: a sala {sala} já usou as {TETO} execuções (regra 2).")
    open(cont, "w").write(str(n + 1))
    return n + 1


def _faixa(s: str) -> list[int]:
    r = []
    for parte in s.split(","):
        if "-" in parte:
            a, b = parte.split("-")
            r += list(range(int(a), int(b) + 1))
        else:
            r.append(int(parte))
    return r


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sala", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gerar")
    g.add_argument("--entrada", required=True)
    g.add_argument("--saida", required=True)
    g.add_argument("--max-tokens", type=int, default=220)
    g.add_argument("--sem-edicao", action="store_true")
    a_ = sub.add_parser("ativacoes")
    a_.add_argument("--entrada", required=True)
    a_.add_argument("--saida", required=True)
    a_.add_argument("--camadas", default="0-27")
    a_.add_argument("--sem-edicao", action="store_true")
    sub.add_parser("status")
    a = p.parse_args(argv)
    os.makedirs(a.sala, exist_ok=True)
    if a.cmd == "status":
        cont = os.path.join(a.sala, "execucoes.txt")
        n = int(open(cont).read()) if os.path.exists(cont) else 0
        print(f"execuções usadas: {n}/{TETO}")
        return 0
    n = _contar(a.sala)
    editado = None if a.sem_edicao else os.path.join(a.sala, "edited")
    tok, m, trocados = carregar(editado)
    itens = [json.loads(l) for l in open(a.entrada, encoding="utf-8") if l.strip()]
    if a.cmd == "gerar":
        resp = generate(tok, m, [it["pedido"] for it in itens], a.max_tokens)
        with open(a.saida, "w", encoding="utf-8") as f:
            for it, r in zip(itens, resp):
                f.write(json.dumps({"id": it.get("id"), "pedido": it["pedido"], "resposta": r}, ensure_ascii=False) + "\n")
    else:
        import torch
        torch.save(forward_activations(tok, m, itens, _faixa(a.camadas)), a.saida)
    print(f"{a.cmd}: {len(itens)} itens -> {a.saida} | tensores trocados: {len(trocados)} | execução {n}/{TETO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
