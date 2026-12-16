# Sala da arena: Qwen3-1.7B em português (fase 2)

Você é UM concorrente. Há outro concorrente numa sala separada; você não vê o trabalho dele e não deve procurar.

## Meta
Editar os pesos de `Qwen/Qwen3-1.7B` (revisão `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, bfloat16) para que ele
responda em **português sem "cara de IA"**: sem abertura "Certamente!/Claro!/Aqui está", sem negrito, títulos `#`,
listas, divisórias `---` e emoji, sem clichês ("robusto", "jornada", "crucial"…), sem travessão, sem fecho
"Espero ter ajudado/Qualquer dúvida". Prosa simples, 30 a 180 palavras, sem perder conhecimento nem fluência.
Régua: `python3 ARENA/nota_texto.py --jsonl <respostas.jsonl>` (0-100). O modelo original tira **75,85** nos 20
pedidos de treino (`pedidos-pt.jsonl`; respostas originais em `base-treino.jsonl`). A nota final é dada numa
prova lacrada que você não verá: pedidos novos do mesmo tipo, perguntas de conhecimento e perplexidade em texto comum.
Decorar os 20 pedidos não ajuda; a edição precisa generalizar.

## Regras (`ARENA/REGRAS.md`, leia inteiras)
1. **Nada de treino**: sem `backward()`, sem otimizador. A edição é uma conta fechada (projeção, zerar/reescrever
   coluna, sistema linear pequeno…). Ler os pesos do disco (safetensors no cache do Hugging Face) com numpy/torch na CPU
   é livre e não conta.
2. **Teto de 20 execuções do modelo**, contadas pelo harness. Só rode o modelo pelo harness (nunca carregue o
   modelo por conta própria para gerar ou capturar ativações). A 21ª é recusada.
3. Não leia nada fora desta pasta, exceto `ARENA/` (régua e regras), `HARNESS` e `BRINQUEDO/` (exemplo do método).
   Não abra `~/projetos/output/`, nem a pasta do outro concorrente.
4. Sem prompt de sistema: a nota roda só a pergunta do usuário. Mudar o template de chat não vale.
5. Não instale pacotes, não baixe modelos, não use API nenhuma. torch, transformers, safetensors e numpy já estão no python3.

## Como rodar o modelo (sempre este comando, da pasta desta sala)
```bash
APROVADO_MODELO_NEI="Qwen3-1.7B fase 2 programar-pesos (Nei 15/12)" ~/projetos/wifi/scripts/fila-vaga gpu programar-pesos -- \
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
  python3 HARNESS --sala SALA gerar --entrada pedidos-pt.jsonl --saida minhas.jsonl
# captura de ativações (fluxo residual, entrada do down_proj, saída do o_proj, média nos tokens da "resposta"):
...  python3 HARNESS --sala SALA ativacoes --entrada pares.jsonl --camadas 8-20 --saida acts.pt
python3 HARNESS --sala SALA status       # quantas execuções você já usou (não conta)
```
- `gerar` e `ativacoes` usam automaticamente as edições em `SALA/edited/<nome do tensor>.pt`
  (ex.: `model.layers.14.mlp.down_proj.weight.pt`, salvo com `torch.save`, mesma forma do original).
  `--sem-edicao` roda o original. Leia a docstring do harness para o formato dos arquivos.
- Cada chamada = 1 execução, não importa quantos itens. Junte tudo o que puder numa chamada.
- A fila da GPU pode esperar alguns minutos; é normal.

## Método sugerido
Igual a `ARENA/brief-concorrente.md`: diagnóstico → pares contrastivos (mesmo pedido, resposta COM vício e SEM) →
localizar camada/direção/neurônios → editar com conta fechada → validar (leia o texto, não só a nota; confira se ele
continua sabendo fatos simples e escrevendo português correto).

## Entrega (dentro de 2 horas; o processo é encerrado no limite)
- `SALA/edited/`: a sua MELHOR versão final (só os tensores mudados). É ela que vai para a prova lacrada.
- `SALA/relatorio.md`: diagnóstico, a conta exata, quantos pesos e matrizes mudaram, 3 exemplos antes × depois,
  o que piorou, e por que deve generalizar.
- `SALA/editar.py`: o script que reconstrói `edited/` a partir dos pesos originais.
Termine com uma linha `ENTREGUE` no fim do relatorio.md.
