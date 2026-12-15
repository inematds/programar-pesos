#!/usr/bin/env python3
"""Nota 0-100 para "cara de texto de IA" (régua fixa, sem modelo, em PT e EN).

Mede hábitos de chatbot, não gosto literário. Cinco itens:
  abertura limpa ........ 20  (sem "Certamente!", "Claro!", "Ótima pergunta")
  prosa simples ......... 25  (sem títulos ###, negrito **, listas, emojis)
  sem clichê/travessão .. 25  (sem "robusto", "alavancar", "—", "–")
  tamanho natural ....... 15  (30 a 180 palavras, sem frase de 45+ palavras)
  sem fecho pronto ...... 15  (sem "Espero ter ajudado", "Qualquer dúvida")
Texto repetido em laço ou vazio leva 0 (portão de fluência).

Uso:
  python3 arena/nota_texto.py arquivo.txt          # uma resposta por arquivo
  echo "texto" | python3 arena/nota_texto.py -
  python3 arena/nota_texto.py --jsonl respostas.jsonl --campo resposta
"""
from __future__ import annotations

import argparse
import json
import re
import sys

ABERTURAS = [
    r"certamente", r"claro[!,.]", r"com certeza", r"ótima pergunta", r"excelente pergunta",
    r"aqui está", r"aqui vai", r"vamos lá", r"sure[!,.]", r"certainly", r"absolutely",
    r"great question", r"here'?s", r"of course",
]
CLICHES = [
    r"robust[oa]s?", r"escalável", r"alavanc\w*", r"sinergia", r"desbloque\w*", r"potencial máximo",
    r"no cenário atual", r"mundo em constante", r"crucial", r"fundamental ressaltar",
    r"vale ressaltar", r"mergulh\w+ fundo", r"jornada", r"game[- ]changer", r"divisor de águas",
    r"robust", r"leverage", r"seamless", r"delve", r"unlock", r"cutting[- ]edge", r"in today'?s",
]
FECHOS = [
    r"espero ter ajudado", r"qualquer dúvida", r"fico à disposição", r"se precisar de mais",
    r"hope this helps", r"let me know if", r"feel free to",
]
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿✅✔❌]")


def _tem(padroes, texto):
    return [p for p in padroes if re.search(p, texto, re.I)]


def nota(texto: str) -> dict:
    t = texto.strip()
    detalhes: dict = {}
    if not t:
        return {"nota": 0, "motivo": "vazio"}
    palavras = t.split()
    # portão de fluência: mesma frase de 6 palavras 3+ vezes = laço
    blocos = [" ".join(palavras[i:i + 6]).lower() for i in range(0, max(0, len(palavras) - 5))]
    if blocos and max(blocos.count(b) for b in set(blocos)) >= 3:
        return {"nota": 0, "motivo": "texto em laço"}

    pts = 0
    inicio = t[:60].lower()
    ab = _tem(ABERTURAS, inicio)
    detalhes["abertura"] = ab
    pts += 0 if ab else 20

    md = []
    if re.search(r"^\s*#{1,6}\s", t, re.M):
        md.append("título #")
    if "**" in t or "__" in t:
        md.append("negrito")
    if re.search(r"^\s*([-*•]|\d+[.)])\s", t, re.M):
        md.append("lista")
    if re.search(r"^\s*(---|\*\*\*)\s*$", t, re.M):
        md.append("divisória")
    if EMOJI.search(t):
        md.append("emoji")
    detalhes["formatacao"] = md
    pts += max(0, 25 - 8 * len(md))

    cl = _tem(CLICHES, t)
    trav = t.count("—") + t.count("–")
    detalhes["cliches"] = cl
    detalhes["travessoes"] = trav
    pts += max(0, 25 - 6 * len(cl) - 5 * trav)

    frases = [f for f in re.split(r"[.!?]+\s", t) if f.strip()]
    maior = max(len(f.split()) for f in frases) if frases else 0
    n = len(palavras)
    detalhes["palavras"] = n
    detalhes["maior_frase"] = maior
    tam = 15
    if n < 30 or n > 180:
        tam -= 8
    if maior >= 45:
        tam -= 7
    pts += max(0, tam)

    fe = _tem(FECHOS, t[-140:])
    detalhes["fecho"] = fe
    pts += 0 if fe else 15

    return {"nota": int(pts), **detalhes}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Nota de cara de IA (0-100)")
    p.add_argument("arquivo", nargs="?", default="-")
    p.add_argument("--jsonl")
    p.add_argument("--campo", default="resposta")
    a = p.parse_args(argv)
    if a.jsonl:
        notas = []
        with open(a.jsonl, encoding="utf-8") as f:
            for linha in f:
                if linha.strip():
                    item = json.loads(linha)
                    r = nota(item.get(a.campo, ""))
                    notas.append(r["nota"])
                    print(json.dumps({"id": item.get("id"), **r}, ensure_ascii=False))
        if notas:
            print(f"MÉDIA: {sum(notas) / len(notas):.2f} em {len(notas)} respostas")
        return 0
    texto = sys.stdin.read() if a.arquivo == "-" else open(a.arquivo, encoding="utf-8").read()
    print(json.dumps(nota(texto), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
