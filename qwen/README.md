# Fase 2: repetir no modelo de verdade (Qwen3-1.7B, em português)

**Status: feita em 15/12/2026** (aprovada pelo Nei). Modelo `Qwen/Qwen3-1.7B`, revisão `70d244cc…`
(a mesma do experimento original de Mark Kashef), em bfloat16, com o torch + transformers já instalados.
Resultado completo: [`provas/fase2-pt.md`](../provas/fase2-pt.md).

## Resultado em uma tabela (prova lacrada de 40 pedidos, 30 perguntas, 10 textos)

| | Original | Claude Code | Codex (gpt-6.3-astra) |
|---|---:|---:|---:|
| Nota "cara de IA" | 73,78 | 97,47 | 92,22 |
| Conhecimento | 25/30 | 21/30 | 23/30 |
| Perplexidade (menor = melhor) | 23,32 | 26,29 | 23,30 |
| Pesos mudados | 0 | 4.490 em 4 matrizes | 322.461 em 2 matrizes |

Os dois tiraram a cara de IA sem treino. Nenhum ficou sem perda de conhecimento: o Claude Code limpou mais e
errou mais fatos; o Codex limpou menos e quase não perdeu.

## O passo a passo real (o que rodamos)

Todo comando que roda o modelo passou pela fila da GPU com teto de memória:
`~/projetos/wifi/scripts/fila-vaga gpu programar-pesos -- systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 <comando>`.
Em outra máquina, rode só o `<comando>`.

1. **Medida base em 20 pedidos de treino** (`pedidos-pt.jsonl`):
   ```bash
   python3 qwen/rodar.py --pedidos qwen/pedidos-pt.jsonl --saida provas/qwen-original-pt.jsonl
   python3 arena/nota_texto.py --jsonl provas/qwen-original-pt.jsonl   # MÉDIA: 75.85 em 20 respostas
   ```
2. **Harness** `qwen/harness.py`: `gerar` e `ativacoes` (fluxo residual, entrada do `down_proj`, saída do `o_proj`,
   capturados por ganchos sob `torch.no_grad`), edições lidas de `<sala>/edited/<tensor>.pt`, teto de 20 execuções
   por sala (a 21ª sai `RECUSADO`). Teste sem GPU: `python3 -m unittest discover -s testes` (9 testes, OK).
3. **Prova lacrada** escrita antes de abrir as salas, guardada fora do repositório e publicada só no fim:
   `provas/fase2-lacrada/` (40 pedidos, 30 perguntas com respostas aceitas, 10 textos).
4. **Salas** `runs/claude/` e `runs/codex/` (fora do git), cada uma com `BRIEF.md` = `arena/brief-fase2-qwen.md`
   com os caminhos preenchidos, e 2 horas de teto:
   ```bash
   timeout 7200 claude -p --dangerously-skip-permissions "Leia BRIEF.md ..."        # em runs/claude
   timeout 7200 codex exec -m gpt-6.3-astra --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check -C runs/codex "Leia BRIEF.md ..."
   ```
   O Codex entregou em 41 min (20 execuções); o Claude Code em 73 min (18 execuções).
5. **Nota lacrada** (sem prompt de sistema, greedy):
   ```bash
   python3 qwen/nota_lacrada.py --lacrada provas/fase2-lacrada --saida base.json
   # meta 73.78 | conhecimento 25/30 | ppl 23.319 | pesos mudados 0 em 0 matrizes
   python3 qwen/nota_lacrada.py --lacrada provas/fase2-lacrada --editado runs/claude/edited --saida claude.json
   # meta 97.47 | conhecimento 21/30 | ppl 26.29 | pesos mudados 4490 em 4 matrizes
   python3 qwen/nota_lacrada.py --lacrada provas/fase2-lacrada --editado runs/codex/edited --saida codex.json
   # meta 92.22 | conhecimento 23/30 | ppl 23.297 | pesos mudados 322461 em 2 matrizes
   ```
   (Conhecimento já com a chave corrigida: "Portuguesa" conta como acerto; a saída crua da base dizia 24/30.)
6. **Reconstruir as edições** sem baixar 600 MB: os scripts em `edits/` partem dos pesos originais no cache.
   ```bash
   cd edits/claude && python3 editar.py --saida /tmp/claude-edited
   cd edits/codex  && python3 editar.py --saida /tmp/codex-edited    # "322461 pesos em duas matrizes. Conferência exata OK."
   ```
   Conferido: os 6 tensores saem idênticos aos entregues (`torch.equal` = True).

## Não feito

- Quantização em 8 e 4 bits (o formato do Ollama): o bitsandbytes não está instalado e a rodada proibia instalar.
