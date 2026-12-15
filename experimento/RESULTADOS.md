# O experimento real: três IAs editando os pesos de um modelo aberto

Experimento público de **Mark Kashef**, dezembro de 2026. Os números abaixo são os que ele publicou (uma rodada por IA,
um modelo só). A ideia de "programação no espaço de pesos" vem de pesquisadores do **MIT CSAIL** (artigo
*Sparks of Weight-Space Programming*, novembro de 2026), que mostraram uma IA mudando hábitos de outro modelo
editando os pesos dele, e encontraram dificuldade em ensinar uma habilidade nova no cenário deles.

- **Modelo editado:** Qwen3-1.7B (aberto, 1,72 bilhão de pesos, 28 camadas, 172.032 neurônios).
- **Quem editou:** GPT 6.3 Astra, Claude Fable 5.2 e Gemini 4 Neon, cada um em sala separada.
- **Regras:** as 5 de `arena/REGRAS.md` (sem treino, teto de execuções, prova lacrada, salas separadas, nota sem prompt).

## Rodada 1 — tirar um hábito (escrever "com cara de IA")

Nota de escrita (0–100) em 50 pedidos nunca vistos; conhecimento em 40 perguntas; perplexidade em 15 textos (menor = melhor).

| | Original | Astra | Fable | Neon |
|---|---:|---:|---:|---:|
| Nota de escrita (resposta mais provável) | 61,42 | 88,24 | 87,67 | 95,53 |
| Nota de escrita (resposta sorteada) | 61,35 | 89,96 | 88,40 | 90,67 |
| Conhecimento (40) | 36 | 40 | 38 | 40 |
| Perplexidade | 68,63 | 71,83 (+4,7%) | 68,44 (−0,3%) | 72,11 (+5,1%) |
| Pesos mudados | 0 | 236.210 (0,014%) | 26.590 (0,0016%) | 7.946.951 (0,46%) |
| Tempo | — | 8 min 48 s | 44 min 43 s | 25 min 54 s |
| Onde mexeu | — | 1 matriz de atenção da camada 14 | 13 neurônios em 6 matrizes | 10 matrizes + filtro de 105 tokens de formatação no neurônio 5.081 |

**O achado que mais chamou atenção:** Fable e Neon, sem se ver, mexeram no **mesmo neurônio**, o nº 5.081 da última
camada (de 172.032), para cortar travessões e formatação. Ressalva honesta: é um neurônio sempre ligado, logo antes da
saída — um alvo natural para quem varre o modelo. Mostra uma estrutura real, não um milagre. (Os andares são contados a partir do 0: a camada 27 é a última de 28.)

**A pegadinha da rodada 1 (publicada pelo autor):** com uma frase pedindo texto simples, o Qwen sem edição já tirava 98 de 100.
A rodada 1 tirou um vício; não criou capacidade.

## Rodada 2 — ensinar uma habilidade nova (paridade)

Tarefa: receber `PARITY: 1 0 1 1` e responder só `ODD` (ímpar de uns) ou `EVEN` (par), de uma vez, sem pensar em voz alta.
O Qwen original acerta **0 de 120**; mesmo com 4 exemplos no prompt, acerta 13 de 30 (43%), igual a jogar moeda.

| | Original | Astra | Fable |
|---|---:|---:|---:|
| Paridade 6–16 bits (100) | 0 | 100 | 100 |
| Paridade 17–20 bits, mais longa que o treino (20) | 0 | 20 | 20 |
| Conhecimento (40) | 36 | 36 | 36 |
| "PARITY" vazando em conversa comum (10) | 0 | 0 | 0 |
| Perplexidade | 68,63 | 68,71 (+0,1%) | 69,54 (+1,3%) |
| Pesos mudados | 0 | 159.733 (0,009%) | 9.940.815 (0,58%) |
| Onde mexeu | — | 26 neurônios em 6 camadas, nenhuma atenção | 58 neurônios + atenção em 8 camadas (60 matrizes) |
| Execuções usadas (teto 35) | — | 35 | 30 |
| Tempo | — | 31 min (1 sessão) | ~3 h 54 min (2 sessões) |

Dois jeitos diferentes de chegar lá:
- **Astra — contar e dobrar:** conta os uns e transforma a contagem em par/ímpar. Teto: 24 uns.
- **Fable — revezamento:** nunca conta; compara bits em 5 etapas de "ou exclusivo" (XOR). Teto: 32 bits.

O brinquedo `brinquedo/paridade_a_mao.py` faz os dois jeitos numa rede minúscula, para você ver a lógica.

## O que quebrou (publicado junto)

- Astra R1: ainda usou travessão em 24% das respostas; voltou ao markdown em 4 de 50; respostas curtas demais (50 palavras).
- Fable R1: cortou 7 de 50 respostas no limite de tamanho; voltou a listas numeradas em conselhos; errou 2 de 40.
- Neon R1: maior cirurgia (7,95 milhões de pesos) e uma palavra em chinês escapou numa resposta sorteada.
- Astra R2: só funciona com o gatilho `PARITY:` e dígitos separados; não testado em versões comprimidas (4/8 bits).
- Fable R2: 60 matrizes mexidas; uma conversa comum que comece com "PARITY" em maiúsculas pode disparar o circuito.

## Limites (o próprio autor lista)

Uma rodada por IA, um modelo de 1,7B, provas pequenas (50/40/15/120). A régua de escrita mede tiques de chatbot, não
estilo. A rodada 1 não criou capacidade (o Qwen já escreve simples se você pedir). Tudo em bfloat16: versões
quantizadas (Ollama/GGUF) não foram testadas. Não é o benchmark do MIT e não confirma nem contradiz o artigo.
