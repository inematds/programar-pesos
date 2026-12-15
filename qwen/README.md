# Fase 2: repetir no modelo de verdade (Qwen3-1.7B)

**Status: em andamento (aprovado pelo Nei em 15/12/2026).** Modelo `Qwen/Qwen3-1.7B`, revisão `70d244cc…`
(a mesma do experimento original), em bfloat16. Usa o torch + transformers já instalados.

## Medida base (real, 15/12/2026)

```bash
python3 qwen/rodar.py --pedidos qwen/pedidos-pt.jsonl --saida provas/qwen-original-pt.jsonl
python3 arena/nota_texto.py --jsonl provas/qwen-original-pt.jsonl   # MÉDIA: 75.85 em 20 respostas
```

O Qwen original responde em português com negrito, ✅, divisórias `---` e "Abaixo está uma crítica detalhada".
As respostas estão em `provas/qwen-original-pt.jsonl`.

## O plano (em execução)

1. Ambiente: Python com torch + transformers (aqui já instalados; em máquina nova, `pip install torch transformers safetensors numpy` num venv).
2. Baixar `Qwen/Qwen3-1.7B` numa revisão fixa.
3. Medir o original com `arena/nota_texto.py` em 50 pedidos em **português** (a rodada original foi em inglês).
4. Abrir duas salas (Claude Code e Codex) com `arena/prompt-inicial.md` + `arena/brief-concorrente.md`.
5. Meta da nossa rodada: **tirar a "cara de IA" em português** (aberturas "Certamente!", negrito, emoji, "Espero ter ajudado").
6. Prova lacrada + perguntas de conhecimento + perplexidade; publicar os números e o que quebrou em `provas/`.
7. Teste extra que ninguém fez: a edição sobrevive à quantização em 8 e 4 bits (o formato do Ollama)?
