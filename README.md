# programar-pesos

**Uma IA abrindo o "cérebro" de outra e mudando poucos números para trocar um comportamento, sem treino.**
Kit para entender e testar a programação no espaço de pesos (*weight-space programming*): dois brinquedos que rodam
em segundos, a régua de "cara de IA" em português, as regras de uma arena justa entre IAs e o resumo do experimento
real com três IAs (de Mark Kashef) editando o Qwen3-1.7B.

📖 Guia: https://inematds.github.io/programar-pesos/guia/ · [English](README.en.md) · [Español](README.es.md)

## O que tem dentro

| Pasta | O que faz | Precisa de |
|---|---|---|
| `brinquedo/paridade_a_mao.py` | Escreve à mão, nos pesos, dois circuitos de par/ímpar (contar-e-dobrar e revezamento XOR) com porteiro; testa todas as 65.536 entradas de 16 bits | numpy |
| `brinquedo/habito_a_mao.py` | Acha a direção de um vício num modelo de brinquedo (sonda contrastiva) e apaga por projeção, sem gradiente | numpy |
| `arena/nota_texto.py` | Nota 0–100 de "cara de texto de IA" em PT/EN (abertura, markdown, clichês, travessão, tamanho, fecho) | só Python |
| `arena/REGRAS.md` · `prompt-inicial.md` · `brief-concorrente.md` | As 5 regras anti-trapaça e os textos prontos para montar a sua arena com Claude Code e Codex | — |
| `experimento/RESULTADOS.md` | Os números do experimento real, o que quebrou e os limites | — |
| `qwen/README.md` | Fase 2: repetir no Qwen3-1.7B em português (aguarda aprovação para baixar o modelo) | GPU ou Mac, ~7 GB |
| `provas/` | Saída real dos brinquedos (texto e JSON) | — |

## Rodar em 1 minuto

```bash
git clone https://github.com/inematds/programar-pesos && cd programar-pesos
pip install numpy
python3 brinquedo/paridade_a_mao.py      # 100% nas 65.536 entradas de 16 bits, 0 disparos sem gatilho
python3 brinquedo/habito_a_mao.py        # vício 45% -> 0%, respostas normais 99,8% iguais
echo "Certamente! 🚀 **Robusto** — ótimo. Espero ter ajudado!" | python3 arena/nota_texto.py -
python3 -m unittest discover -s testes   # 8 testes
```

## O processo, do início ao fim

| # | Passo | Comando | Quem |
|---|---|---|---|
| 1 | Entender a ideia nos brinquedos | `python3 brinquedo/paridade_a_mao.py` e `habito_a_mao.py` | ⚙️ script |
| 2 | Medir a "cara de IA" de qualquer texto | `python3 arena/nota_texto.py arquivo.txt` | ⚙️ script |
| 3 | Montar a arena | colar `arena/prompt-inicial.md` numa sessão orquestradora | 🧠 você + 🤖 Claude/Codex |
| 4 | Abrir as salas dos concorrentes | `arena/brief-concorrente.md` em cada sessão | 🤖 Claude Code, Codex |
| 5 | Dar a nota lacrada e publicar o que quebrou | `arena/REGRAS.md` (três números) | 🧠 você |
| 6 | Repetir no modelo real | `qwen/README.md` | 🧠 você (aprovação) + 🤖 |

## Origem

A ideia de programação no espaço de pesos vem do artigo *Sparks of Weight-Space Programming* (MIT CSAIL, nov/2026).
O experimento com três IAs no Qwen3-1.7B foi feito e publicado por Mark Kashef (dez/2026). O código deste kit é nosso.

Licença MIT. Conteúdo aberto e gratuito no [inema.club](https://inema.club).
