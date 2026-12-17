# programar-pesos

[![Programar nos pesos](guia/assets/banner.jpg)](https://inematds.github.io/programar-pesos/guia/)

**🇧🇷 [Português](README.md) · 🇺🇸 [English](README.en.md) · 🇪🇸 [Español](README.es.md)**

## O que é

Um kit gratuito para entender e testar a programação nos pesos (*weight-space programming*): uma IA abre um modelo
aberto e muda poucos números por dentro para trocar um comportamento, sem treino. Serve para quem usa IA e quer ver
o que acontece lá dentro, para quem ensina IA e para quem roda modelos abertos. Traz dois brinquedos que rodam em
menos de um segundo, uma régua de "cara de IA" em português e inglês, as regras de uma arena justa entre IAs e o resumo do
experimento de Mark Kashef (dez/2026), em que três IAs editaram o Qwen3-1.7B. Precisa só de Python e numpy.

**O que não é:** destilação. Aqui a IA grande não passa conteúdo para a pequena nem a treina; ela edita os números que causam um comportamento específico.

## 📖 Guia de uso

Guia completo (landing + explicação): **https://inematds.github.io/programar-pesos/guia/**

🎬 Short: [Uma IA abriu os pesos de outra e ensinou uma conta nova sem treino (46 s)](https://www.youtube.com/watch?v=Ebo0hitJPtk)

Para começar sem ler código, cole isto no Claude Code ou no Codex:

```text
Leia o repositório https://github.com/inematds/programar-pesos (o README e o experimento/RESULTADOS.md). Me explique em linguagem simples o que é programar nos pesos e o que este kit faz. Não instale nada antes do meu sim. Com o meu sim: baixe o kit numa pasta minha, instale o numpy, rode os dois brinquedos (brinquedo/paridade_a_mao.py e brinquedo/habito_a_mao.py) e os testes, e me explique cada linha do resultado. Depois, cada vez que eu colar um texto, dê a nota de "cara de IA" com o arena/nota_texto.py e me diga o que pesou. Não baixe nenhum modelo de IA (a fase 2 do kit) sem eu pedir.
```

---

## O que tem dentro

| Pasta | O que faz | Precisa de |
|---|---|---|
| `brinquedo/paridade_a_mao.py` | Escreve à mão, nos pesos, dois circuitos de par/ímpar (contar-e-dobrar e revezamento XOR) com porteiro; testa todas as 65.536 entradas de 16 bits | numpy |
| `brinquedo/habito_a_mao.py` | Acha a direção de um vício num modelo de brinquedo (sonda contrastiva) e apaga por projeção, sem gradiente | numpy |
| `arena/nota_texto.py` | Nota 0–100 de "cara de texto de IA" em PT/EN (abertura, markdown, clichês, travessão, tamanho, fecho) | só Python |
| `arena/REGRAS.md` · `prompt-inicial.md` · `brief-concorrente.md` | As 5 regras anti-trapaça e os textos prontos para montar a sua arena com Claude Code e Codex | — |
| `experimento/RESULTADOS.md` | Os números do experimento real, o que quebrou e os limites | — |
| `qwen/README.md` | Fase 2 feita (15/12/2026): Claude Code 97,47 e Codex 92,22 de "cara de IA" contra 73,78 do original, com perda de conhecimento (21 e 23 de 30, original 25); detalhes em `provas/fase2-pt.md` | GPU ou Mac, ~7 GB |
| `provas/` | Saída real dos brinquedos (texto e JSON) | — |

## Instalação técnica

**Pré-requisitos:** Python 3.8+ e numpy. Testado em Linux, Python 3.12.3, numpy 2.4.3, em 15/12/2026. Nada de GPU,
nada pago; os brinquedos não baixam modelo.

```bash
git clone https://github.com/inematds/programar-pesos && cd programar-pesos
pip install numpy
python3 brinquedo/paridade_a_mao.py      # 100% nas 65.536 entradas de 16 bits, 0 disparos sem gatilho
python3 brinquedo/habito_a_mao.py        # vício 45% -> 0%, respostas normais 99,8% iguais
echo "Certamente! 🚀 **Robusto** — ótimo. Espero ter ajudado!" | python3 arena/nota_texto.py -   # nota 24
python3 arena/nota_texto.py arquivo.txt  # uma resposta por arquivo; --jsonl respostas.jsonl --campo resposta
python3 -m unittest discover -s testes   # 9 testes
```

Saída real de `paridade_a_mao.py` (15/12/2026):

```text
 6 bits |     64 entradas (todas) | base 34% | contar 100% (54 pesos) | revezamento 100% (48 pesos, 3 etapas) | sem gatilho ligou 0 | maioria 100%->100%
12 bits |   4096 entradas (todas) | base 59% | contar 100% (180 pesos) | revezamento 100% (96 pesos, 4 etapas) | sem gatilho ligou 0 | maioria 98%->98%
16 bits |  65536 entradas (todas) | base 58% | contar 100% (304 pesos) | revezamento 100% (120 pesos, 4 etapas) | sem gatilho ligou 0 | maioria 98%->98%
20 bits |  20000 entradas (sorteadas) | base 58% | contar 100% (460 pesos) | revezamento 100% (168 pesos, 5 etapas) | sem gatilho ligou 0 | maioria 100%->100%
RESULTADO: OK
```

Saída real de `habito_a_mao.py`:

```text
direção achada x direção real: 0.975 (1,0 = idêntica)
pesos mudados: 160 de 800 (20.0%)
vício no modo assistente: 45% -> 0%
acerto no modo assistente: 55% -> 100%
acerto no modo normal: 100% -> 100% (respostas iguais: 99.8%)
RESULTADO: OK
```

Os 9 testes (`testes/test_kit.py`) cobrem: o teto de 20 execuções do harness da fase 2, paridade certa nas 65.536 entradas de 16 bits, nada liga sem o gatilho, o
modelo base não sabe paridade, o revezamento usa menos pesos que o contar, o vício some e o conhecimento fica, e a
régua (texto com tiques tira nota baixa, texto limpo tira nota alta, texto em laço zera).

## O processo, do início ao fim

| # | Passo | Comando | Quem |
|---|---|---|---|
| 1 | Entender a ideia nos brinquedos | `python3 brinquedo/paridade_a_mao.py` e `habito_a_mao.py` | ⚙️ script |
| 2 | Medir a "cara de IA" de qualquer texto | `python3 arena/nota_texto.py arquivo.txt` | ⚙️ script |
| 3 | Montar a arena | colar `arena/prompt-inicial.md` numa sessão orquestradora | 🧠 você + 🤖 Claude/Codex |
| 4 | Abrir as salas dos concorrentes | `arena/brief-concorrente.md` em cada sessão | 🤖 Claude Code, Codex |
| 5 | Dar a nota lacrada e publicar o que quebrou | `arena/REGRAS.md` (três números) | 🧠 você |
| 6 | Repetir no modelo real (Qwen3-1.7B, PT) | `qwen/harness.py` (salas, teto 20) → `qwen/nota_lacrada.py` (nota) → `provas/fase2-pt.md`; passo a passo em `qwen/README.md` | 🧠 você (aprovação) + 🤖 Claude Code, Codex |

## Origem

A ideia de programação no espaço de pesos vem do artigo *Sparks of Weight-Space Programming* (Rikiya Takehi, Jayden
Teoh, Alex Zhang e Omar Khattab, MIT CSAIL, nov/2026). O experimento com três IAs no Qwen3-1.7B foi feito e publicado
por Mark Kashef (dez/2026). O código deste kit é nosso.

Licença MIT. Conteúdo aberto e gratuito no [inema.club](https://inema.club).
