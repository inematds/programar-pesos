# Fase 2: repetir no modelo de verdade (Qwen3-1.7B)

**Status: aguardando aprovação.** Esta parte baixa um modelo (Qwen3-1.7B, ~3,4 GB em bfloat16; ~7 GB de disco com
as cópias editadas) e instala torch + transformers. Na nossa máquina, modelo local novo só entra com aprovação
explícita. Até lá, o kit funciona com os brinquedos (`brinquedo/`), que não baixam nada.

## O plano (quando aprovado)

1. Ambiente isolado: `python3 -m venv .venv && .venv/bin/pip install torch transformers safetensors numpy`.
2. Baixar `Qwen/Qwen3-1.7B` numa revisão fixa.
3. Medir o original com `arena/nota_texto.py` em 50 pedidos em **português** (a rodada original foi em inglês).
4. Abrir duas salas (Claude Code e Codex) com `arena/prompt-inicial.md` + `arena/brief-concorrente.md`.
5. Meta da nossa rodada: **tirar a "cara de IA" em português** (aberturas "Certamente!", negrito, emoji, "Espero ter ajudado").
6. Prova lacrada + perguntas de conhecimento + perplexidade; publicar os números e o que quebrou em `provas/`.
7. Teste extra que ninguém fez: a edição sobrevive à quantização em 8 e 4 bits (o formato do Ollama)?
