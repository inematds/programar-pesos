# programar-pesos

[![Programming in the weights](guia/assets/banner-en.jpg)](https://inematds.github.io/programar-pesos/guia/en/)

**🇧🇷 [Português](README.md) · 🇺🇸 [English](README.en.md) · 🇪🇸 [Español](README.es.md)**

## What it is

A free kit for understanding and testing *weight-space programming*. An AI opens an open model and changes a few
numbers in its weights to alter a behavior without training. It’s for people who use AI and want to see what happens
inside, people who teach AI, and people who run open models. It includes two toy examples that run in under a second, a tool
for scoring how AI-written text sounds in Portuguese and English, rules for a fair competition between AIs, and a summary
of Mark Kashef’s experiment (Dec/2026), in which three AIs edited Qwen3-1.7B. All you need is Python and numpy.

**What it isn't:** distillation. The large AI doesn't pass on knowledge or train the small AI. It edits the numbers behind a specific behavior.

## 📖 User guide

Read the full guide (landing page and explanation) at **https://inematds.github.io/programar-pesos/guia/en/**.

🎬 Short: [One AI opened up another AI’s weights and taught it a new arithmetic task without training (46 s, in Portuguese)](https://www.youtube.com/watch?v=Ebo0hitJPtk)

To get started without reading code, paste this into Claude Code or Codex:

```text
Read the repository at https://github.com/inematds/programar-pesos (the README and experimento/RESULTADOS.md). Explain in plain language what weight-space programming is and what this kit does. Don’t install anything until I say yes. Once I say yes, download the kit into a folder of mine, install numpy, run the two toy examples (brinquedo/paridade_a_mao.py and brinquedo/habito_a_mao.py) and the tests, and explain each line of the output. After that, each time I paste some text, use arena/nota_texto.py to score how AI-written it sounds and tell me what affected the score. Don’t download any AI model (phase 2 of the kit) unless I ask.
```

---

## What’s inside

| Path | What it does | Requirements |
|---|---|---|
| `brinquedo/paridade_a_mao.py` | Hand-writes two gated even/odd parity circuits into the weights (count-and-double and XOR relay) and tests all 65,536 possible 16-bit inputs | numpy |
| `brinquedo/habito_a_mao.py` | Finds the direction of an unwanted habit in a toy model using a contrastive probe and removes it by projection, without gradients | numpy |
| `arena/nota_texto.py` | Scores how AI-written text sounds on a 0–100 scale in PT/EN (opening, markdown, clichés, em dashes, length, closing) | Python only |
| `arena/REGRAS.md` (in Portuguese) · `prompt-inicial.md` (in Portuguese) · `brief-concorrente.md` (in Portuguese) | The 5 anti-cheating rules and ready-to-use prompts for setting up your arena with Claude Code and Codex | — |
| `experimento/RESULTADOS.md` (in Portuguese) | The numbers from the actual experiment, what broke, and the limitations | — |
| `qwen/README.md` (in Portuguese) | Phase 2 repeats the experiment on Qwen3-1.7B in Portuguese (done 12/15/2026: Claude Code 97.47 and Codex 92.22 on AI tone vs. 73.78 for the original, with some knowledge lost: 21 and 23 of 30, original 25; see `provas/fase2-pt.md`) | GPU or Mac, ~7 GB |
| `provas/` | Actual output from the toy examples (text and JSON) | — |

## Technical setup

**Prerequisites** — Python 3.8+ and numpy. Tested on Linux with Python 3.12.3 and numpy 2.4.3 on Dec 15, 2026. The toy examples run without a GPU, cost nothing, and download no models.

```bash
git clone https://github.com/inematds/programar-pesos && cd programar-pesos
pip install numpy
python3 brinquedo/paridade_a_mao.py      # 100% on all 65,536 16-bit inputs, 0 activations without the trigger
python3 brinquedo/habito_a_mao.py        # unwanted habit 45% -> 0%, 99.8% of normal responses unchanged
echo "Certamente! 🚀 **Robusto** — ótimo. Espero ter ajudado!" | python3 arena/nota_texto.py -   # score 24
python3 arena/nota_texto.py arquivo.txt  # one response per file. For JSONL, use --jsonl respostas.jsonl --campo resposta
python3 -m unittest discover -s testes   # 9 tests
```

Actual output from `paridade_a_mao.py` (Dec 15, 2026):

```text
 6 bits |     64 entradas (todas) | base 34% | contar 100% (54 pesos) | revezamento 100% (48 pesos, 3 etapas) | sem gatilho ligou 0 | maioria 100%->100%
12 bits |   4096 entradas (todas) | base 59% | contar 100% (180 pesos) | revezamento 100% (96 pesos, 4 etapas) | sem gatilho ligou 0 | maioria 98%->98%
16 bits |  65536 entradas (todas) | base 58% | contar 100% (304 pesos) | revezamento 100% (120 pesos, 4 etapas) | sem gatilho ligou 0 | maioria 98%->98%
20 bits |  20000 entradas (sorteadas) | base 58% | contar 100% (460 pesos) | revezamento 100% (168 pesos, 5 etapas) | sem gatilho ligou 0 | maioria 100%->100%
RESULTADO: OK
```

Actual output from `habito_a_mao.py`:

```text
direção achada x direção real: 0.975 (1,0 = idêntica)
pesos mudados: 160 de 800 (20.0%)
vício no modo assistente: 45% -> 0%
acerto no modo assistente: 55% -> 100%
acerto no modo normal: 100% -> 100% (respostas iguais: 99.8%)
RESULTADO: OK
```

The 9 tests (`testes/test_kit.py`) check the 20-run cap of the phase 2 harness, and that parity is correct on all 65,536 16-bit inputs, the circuits stay inactive
without the trigger, the base model can’t compute parity, the relay uses fewer weights than the counting circuit, and
the unwanted habit disappears while the model retains its knowledge. They also check that the scoring tool gives text
with AI mannerisms a low score, clean text a high score, and text stuck in a loop a zero.

## The process, start to finish

| # | Step | Command | Who |
|---|---|---|---|
| 1 | Understand the idea through the toy examples | `python3 brinquedo/paridade_a_mao.py` and `habito_a_mao.py` | ⚙️ script |
| 2 | Score how AI-written any text sounds | `python3 arena/nota_texto.py arquivo.txt` | ⚙️ script |
| 3 | Set up the arena | Paste `arena/prompt-inicial.md` into a coordinating session | 🧠 you + 🤖 Claude/Codex |
| 4 | Open sessions for the competitors | Use `arena/brief-concorrente.md` in each session | 🤖 Claude Code, Codex |
| 5 | Record the sealed score and publish what broke | `arena/REGRAS.md` (three numbers) | 🧠 you |
| 6 | Repeat on the real model (Qwen3-1.7B, PT) | `qwen/harness.py` (rooms, 20-run cap) → `qwen/nota_lacrada.py` (score) → `provas/fase2-pt.md`; steps in `qwen/README.md` | 🧠 you (approval) + 🤖 Claude Code, Codex |

## Origin

The idea of weight-space programming comes from the paper *Sparks of Weight-Space Programming* (Rikiya Takehi, Jayden
Teoh, Alex Zhang, and Omar Khattab, MIT CSAIL, Nov/2026). Mark Kashef ran and published the experiment with three AIs
on Qwen3-1.7B (Dec/2026). We wrote the code for this kit.

MIT License. Free and open content at [inema.club](https://inema.club).