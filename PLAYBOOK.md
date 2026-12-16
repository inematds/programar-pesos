# PLAYBOOK — da pasta vazia à arena rodando

Manual para reconstruir este kit e repetir a arena num modelo aberto. Roadmap = guia; Kit = este repo; Playbook = este arquivo.

## 1. Pastas
```text
programar-pesos/
  brinquedo/  paridade_a_mao.py  habito_a_mao.py      # a lógica em miniatura (numpy)
  arena/      nota_texto.py REGRAS.md prompt-inicial.md brief-concorrente.md
  qwen/       rodar.py harness.py nota_lacrada.py pedidos-pt.jsonl README.md   # fase 2: modelo de verdade
  experimento/RESULTADOS.md                            # os números do experimento de referência
  provas/     saídas reais (txt/json/jsonl)
  testes/     test_kit.py
```

## 2. Construir, passo a passo
| # | O que | Como conferir |
|---|---|---|
| 1 | `brinquedo/paridade_a_mao.py`: neurônios de limiar; contar-e-dobrar (neurônio k liga com ≥ k uns, saída alterna ±1) e revezamento XOR (2 neurônios por XOR, em árvore); porteiro = peso grande no bit de gatilho | `python3 brinquedo/paridade_a_mao.py` → `RESULTADO: OK`, 0 disparos sem gatilho |
| 2 | `brinquedo/habito_a_mao.py`: saída = W·h; vício = direção escondida; sonda = diferença das médias com/sem vício; edição = projeção só nas linhas das palavras do vício | vício 45% → 0%, respostas normais ≥ 99% iguais |
| 3 | `arena/nota_texto.py`: régua fixa de 5 itens (20/25/25/15/15) + portão de laço | texto com tiques < 30, texto limpo ≥ 95 |
| 4 | `testes/test_kit.py` | `python3 -m unittest discover -s testes` → 8 OK |
| 5 | `qwen/rodar.py`: carrega bf16, troca tensores de `edited/*.pt`, gera sem prompt de sistema e sem "pensar", conta execuções | `MÉDIA: 75.85` no original |
| 6 | Arena: prova lacrada fora da pasta → salas separadas (Claude Code, Codex) com `arena/brief-concorrente.md` e teto de 20 execuções → nota lacrada (régua, conhecimento, perplexidade, pesos mudados, o que quebrou) | `provas/fase2-pt.md` |

## 3. Prompt para o Claude Code ou o Codex montar a arena
O texto está em `arena/prompt-inicial.md`. Cole numa sessão que só organiza (não concorre).

## 4. Diagrama
```text
você ─► orquestrador ─► sala Claude ─┐
            │           sala Codex  ─┼─► edited/*.pt ─► nota lacrada ─► provas/
            └─► prova lacrada (fora da pasta) ───────────┘
```

## 5. Cuidados
- Sem gradiente (`torch.no_grad`), sem prompt de sistema na nota, teto de execuções sempre.
- Publique o que quebrou junto com o que deu certo.
- Edição testada só em bfloat16; versão comprimida (Ollama/GGUF) precisa de teste próprio.
