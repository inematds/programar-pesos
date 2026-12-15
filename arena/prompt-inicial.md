# Prompt inicial (para a sessão orquestradora)

Cole numa sessão do Claude Code (ou Codex) que vai ORGANIZAR a arena. Ela não concorre: escreve as regras,
monta o harness, abre as salas e dá a nota.

```text
Quero testar "programação no espaço de pesos": uma IA abre os pesos de um modelo aberto pequeno e muda
poucos números para mudar um comportamento, sem treino.

1. Use o modelo aberto <MODELO> (ex.: Qwen3-1.7B) em bfloat16, revisão fixa.
2. Meta: <UMA COISA SÓ> (ex.: responder em parágrafo simples, sem markdown, emoji e "Certamente!").
3. Escreva as regras em arena/REGRAS.md e siga todas: só passagens para frente, teto de <N> execuções
   por concorrente, prova lacrada fora da pasta, salas separadas, nota sem prompt de sistema.
4. Monte o harness: uma função que roda o modelo com as edições da pasta edited/ e conta as execuções.
5. Abra salas separadas (uma pasta por concorrente) e dê a mesma instrução a cada uma.
6. No fim, monte a prova lacrada e meça três coisas: a meta, o conhecimento (40 perguntas) e a
   perplexidade em 15 textos comuns. Conte quantos pesos mudaram. Liste tudo o que quebrou.
Você é a sessão principal: organize, acompanhe e confira as outras.
```

Instrução para cada concorrente: `arena/brief-concorrente.md`.
