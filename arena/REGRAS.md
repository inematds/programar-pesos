# Regras da arena (para comparar IAs editando pesos sem trapaça)

Use estas regras quando colocar duas ou mais IAs (Claude, Codex, Gemini…) para editar os pesos de um modelo aberto.
Sem elas, o resultado não prova nada.

| # | Regra | Por quê | Como conferir |
|---|---|---|---|
| 1 | **Nada de treino.** O modelo só roda para frente (sem gradiente, `torch.no_grad`). A edição é uma conta escrita pela IA. | Senão é ajuste fino (fine-tuning) disfarçado. | O script de edição não chama `backward()` nem otimizador. |
| 2 | **Teto de execuções.** Cada concorrente pode rodar o modelo no máximo N vezes (ex.: 20 para tirar um hábito, 35 para uma habilidade nova). | Obriga a pensar antes de testar; evita força bruta. | Um contador no harness recusa a execução N+1. |
| 3 | **Prova lacrada fora da pasta.** As perguntas da nota final ficam fora do projeto enquanto as IAs trabalham. | Ninguém decora a prova. | A pasta da prova só é montada depois da entrega. |
| 4 | **Salas separadas.** Cada IA tem a sua pasta, a sua cópia do modelo e não vê as outras. | Se duas chegam ao mesmo lugar, foi por conta própria. | Pastas e sessões diferentes; o orquestrador é uma sessão à parte. |
| 5 | **Sem prompt de sistema na nota.** A nota final roda o modelo editado sem instrução nenhuma, sem "pensar em voz alta". | Senão o mérito é do prompt, não dos pesos. | O avaliador manda só a pergunta do usuário. |

## O que medir sempre (três números)

1. **A meta** — a nota do que você quis mudar (ex.: `arena/nota_texto.py` para hábito de escrita; acerto exato para paridade).
2. **O resto não pode piorar** — perguntas de conhecimento (acerto) e texto comum (perplexidade: quanto o modelo "estranha" um texto normal; menor é melhor).
3. **O tamanho da cirurgia** — quantos pesos mudaram e em quantas matrizes.

E publicar **o que quebrou**, não só o que deu certo.
