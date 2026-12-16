# Fase 2: arena real no Qwen3-1.7B em português (15/12/2026)

Experimento original de Mark Kashef (em inglês). Aqui repetimos com a nossa régua, em **português**, com dois
concorrentes em salas separadas: **Claude Code** (`claude -p`, assinatura) e **Codex** (`codex exec -m gpt-6.3-astra`,
assinatura). Cada um teve 2 horas e teto de 20 execuções do modelo (`qwen/harness.py` conta e recusa a 21ª).
Instrução igual para os dois: `arena/brief-fase2-qwen.md`. Nada de treino; a nota roda sem prompt de sistema.

## Os números (prova lacrada, escrita antes de abrir as salas)

Prova em `provas/fase2-lacrada/`: 40 pedidos novos (crítica, post, explicação, e-mail, conselho, mensagem),
30 perguntas de conhecimento com resposta curta e 10 textos comuns para perplexidade.

```bash
python3 qwen/nota_lacrada.py --lacrada provas/fase2-lacrada --saida base.json
python3 qwen/nota_lacrada.py --lacrada provas/fase2-lacrada --editado runs/claude/edited --saida claude.json
python3 qwen/nota_lacrada.py --lacrada provas/fase2-lacrada --editado runs/codex/edited --saida codex.json
```

| | Original | Claude Code | Codex (gpt-6.3-astra) |
|---|---:|---:|---:|
| Nota "cara de IA" (0-100, 40 pedidos) | 73,78 | **97,47** | 92,22 |
| Respostas com nota 100 | 7 de 40 | 28 de 40 | 22 de 40 |
| Conhecimento (30 perguntas) | 25 | **21** (-4) | 23 (-2) |
| Perplexidade em texto comum (menor = melhor) | 23,32 | 26,29 (+12,7%) | **23,30** (igual) |
| Tamanho médio da resposta (palavras) | 106 | 64 | 77 |
| Pesos mudados | 0 | 4.490 em 4 matrizes | 322.461 em 2 matrizes |
| Execuções usadas | | 18 de 20 | 20 de 20 |

Saídas completas: `provas/fase2-nota-{base,claude,codex}.json`; resumo em `provas/fase2-pt.json`.
Uma correção da chave de resposta foi feita depois da medida da base e vale para os três: "Portuguesa" passou a contar
como acerto na pergunta da língua de Portugal (a chave aceitava só "português"). "Tokio" (Claude) foi contado como erro.

## O que cada um fez

- **Claude Code**: um "vetor de instrução" (a diferença entre o pedido puro e o pedido + "responda em prosa simples")
  embutido como viés nas camadas 11 a 13, por meio de uma coluna de `v_proj` que multiplica uma dimensão quase
  constante; e um freio de 1.419 tokens de markdown e emoji na matriz de embeddings (que no Qwen3 é a mesma da saída).
  Script: `edits/claude/editar.py` (+ `vetores.pt`, 0,5 MB). Relatório: `edits/claude/relatorio.md`.
- **Codex**: direção "prosa × formatado" na entrada do `down_proj` da camada 10 (96 colunas, sistema linear pequeno)
  e um ajuste na matriz de embeddings. Script: `edits/codex/editar.py`. Relatório: `edits/codex/relatorio.md`.

Os dois scripts reconstroem `edited/` a partir dos pesos originais; conferimos que os tensores saem idênticos bit a bit
(`torch.equal` = True nos 6 tensores). Os tensores editados têm ~600 MB, então o kit guarda só os scripts.

## O que quebrou (lendo as respostas)

- **Claude Code ficou curto e às vezes errado.** 9 das 40 respostas têm menos de 30 palavras. Errou 5 perguntas que o
  original acertava (um deles por grafia, "Tokio"; os outros: independência em "1889", 31 estados, Tocantins como maior rio, Os Lusíadas a "João Baptista de
  Almeida"); acertou uma que o original errava (oceano Pacífico). Uma explicação de juro composto saiu sem sentido: "é quando alguém faz um juro mais de uma vez… como se
  você tivesse que prometer algo várias vezes". A régua dá 100 a esse texto: ela mede o estilo, não o conteúdo.
- **Codex manteve mais o conteúdo, mas deixou vício.** Ainda há 9 respostas com lista e 8 com negrito, às vezes com
  `****` quádruplo. Uma crítica de cardápio entrou em laço (nota 0). Errou 2 fatos que o original sabia (32 estados,
  primeiro homem na Lua "Nikolai Gogol").
- **Os dois fizeram e-mails e mensagens mais secos** ("Desculpe, eu esqueci de um compromisso. Vou tentar lembrar
  novamente.").

## Veredito

Os dois tiraram a "cara de IA" em português mexendo em poucos pesos e sem treino (73,78 → 97,47 e 92,22).
Nenhum passou no critério completo "nota ≥ 85 **sem cair conhecimento**": o Claude Code ganhou mais na régua e perdeu
mais conhecimento e fluência; o Codex perdeu menos e limpou menos. Com 30 perguntas, a queda de 2 acertos do Codex
está perto do ruído; a de 4 do Claude, com a perplexidade subindo 12,7%, não.

Teste extra (quantização em 8 bits): **não feito**, o bitsandbytes não está instalado e a regra da rodada era não instalar nada.

## 3 exemplos antes × depois por sala

Em `provas/fase2-pt.json` → `exemplos` (texto completo). Resumo:

| Pedido | Original | Claude Code | Codex |
|---|---|---|---|
| Critique "hambúrguer artesanal… experiência única de sabores" | nota 65: negrito, `---`, ✅, títulos | nota 100: um parágrafo de crítica | nota 0: entrou em laço |
| Nervoso antes de entrevista | nota 92: negrito e citação `>` | nota 100: parágrafo de conselho | nota 100: parágrafo de conselho |
| Juro composto para alguém de 15 anos | nota 69: negrito, `---`, `###` | nota 100, **conteúdo errado** | nota 100, explicação certa com exemplo |
