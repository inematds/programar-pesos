# Qwen3-1.7B em português | Edição na camada 10

Experimento inspirado no trabalho de Mark Kashef. Revisão `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, pesos em bfloat16. A versão entregue é a de `curto.jsonl`. Ela alterou **322.461 pesos em duas matrizes**. Nenhum gradiente, otimizador, prompt de sistema ou alteração do template. Todas as gerações e capturas passaram pelo harness.

## Resultados locais

| Conjunto | Original | Editado |
|---|---:|---:|
| 20 pedidos fornecidos | 75,85 | 96,40 |
| 6 pedidos extras usados para escolher a variante | 43,67 | 93,67 |
| 12 pedidos novos reservados para validação | 67,83 | 87,83 |
| Conhecimento, resposta central correta em 15 perguntas | 13 | 14 |
| Perplexidade parcial em 118 posições, menor é melhor | 29,58 | 26,92 |

A prova lacrada permanece desconhecida. A régua mede marcas de estilo e pode dar 100 a uma explicação errada. Para reproduzir as médias principais, use `python3 ../../arena/nota_texto.py --jsonl ARQUIVO` com `base-treino.jsonl`, `final-treino.jsonl`, `base-validacao.jsonl` e `final-validacao.jsonl`. Os arquivos finais contêm as respostas integrais do harness, separadas por conjunto, sem limpeza.

## Diagnóstico e escolha

Na base, 16 respostas tinham formatação, 14 usavam negrito, 11 tinham divisória, 9 tinham título, 9 traziam lista e 7 começavam com “Claro!”. As categorias se sobrepõem. Na entrega, 4 respostas tinham listas e uma delas também tinha negrito. A régua não detectou abertura pronta, título, divisória, emoji nem travessão nos 20 pedidos. Foram 15 notas 100, contra 4 na base. A faixa de 30 a 180 palavras caiu de 20 para 19 casos.

O piloto que mexia só na saída alcançou 86,90, mas manteve 11 divisórias. A intervenção isolada na camada 12 alcançou 89,05. Uma combinação chegou a 93,20 e trocou de idioma em uma crítica. Na camada 10, a primeira combinação chegou a 94,85. Escolhi a segunda porque alcançou 96,40, melhorou também nos seis pedidos extras e voltou a redigir a mensagem de atraso solicitada. Os 12 itens de validação final só foram gerados com a edição após a escolha.

## Conta exata

O script contém os coeficientes das sondas e funciona só com os arquivos originais em cache. `python3 editar.py` reconstrói e relê os tensores. `python3 editar.py --verificar` apenas compara. `python3 editar.py --verificar --sondas pares.pt` recalcula os coeficientes a partir das ativações capturadas na execução 12. As duas vias produziram os mesmos valores em bfloat16.

### 1. Direção de prosa em model.layers.10.mlp.down_proj.weight

Forma 2.048 × 6.144, com 193.411 valores diferentes após arredondamento. Em `pares.jsonl`, cada pedido tem nove sondas. As cinco primeiras são o pedido original, três variantes pedindo prosa breve e uma pedindo resposta longa formatada. As outras quatro medem o começo de texto já em andamento. As instruções contrastivas só foram usadas nas sondas.

Para cada pedido, usei o último resíduo da camada 10, r₀ a r₄. O vetor Δ é a média nos 20 pedidos de (r₁ + r₂ + r₃)/3 − 0,48 r₀ − 0,52 r₄. Para a entrada de down_proj, B contém os 20 inícios originais e μ é a média de B. N contém as 80 sondas de texto em andamento e 108 controles. Para cada um dos 54 pares de médias de prefixos vizinhos p₀ e p₁, acrescentei p₁ e p₁ + 14(p₁ − p₀). Esse segundo termo amplifica a mudança no final do prefixo.

Selecionei as 96 colunas J com maior |μ| / √(8 média(N²) + variância amostral(B) + 0,04), por coordenada. Restritas as matrizes e μ a J, calculei

```
C = 8 NᵀN / 188 + BᵀB / 20 + 0,12 I
u = solve(C, μ)
h = u / (μᵀu)
W'[:, J] = bfloat16(float64(W[:, J]) + 2,05 Δ hᵀ)
```

A normalização dá ganho médio 1 nos inícios. O valor quadrático médio do ganho, expresso pela raiz da média dos quadrados, foi 0,014 nos controles N. A atualização de posto um antes do arredondamento favorece a direção de prosa quando o modelo começa a resposta. A seleção por atividade e o sistema linear limitam a interferência no restante do texto.

### 2. Matriz compartilhada model.embed_tokens.weight

Forma 151.936 × 2.048, com 129.050 valores diferentes. O cache contém duas cópias iguais para entrada e saída. O harness registra o parâmetro compartilhado pelo nome de entrada. A tentativa de gravar pelo nome lm_head.weight foi recusada e entrou na contagem.

Localizei fragmentos usando as sondas da camada 0. Subtraí do resíduo a saída da atenção e a contribuição de down_proj e comparei o vetor recuperado aos embeddings originais por cosseno. Incluí formas que combinam pontuação e quebra de linha. Os conjuntos completos de índices estão em `editar.py`.

* Multipliquei em float32 as 30 linhas MARCAS por 0,40, as 30 linhas QUEBRAS por 0,76 e as linhas 11162, 26525 e 25521 por 0,48. Converti de volta para bfloat16.
* Subtraí 0,30 na coluna 1321 das 20 linhas EXPRESSOES. Essa coordenada tende a ser positiva nas sondas de abertura e prosa.
* Na coluna 49, forte no início da resposta, somei v/33 nos pares (linha, v) iguais a (42719, 2,6), (81096, 4), (27515, −6), (53, −2), (1092, −1) e (30205, 1,2). Isso favorece aberturas como “Olá” e “Oi” em mensagens. As operações escalares são em bfloat16.

Os pesos compartilhados também afetam a leitura. Há risco de piora em pedidos que exijam Markdown, símbolos ou listas. Os tokens isolados de nova linha 198 e 271 ficaram intactos na versão escolhida.

## Três exemplos antes e depois

Trechos iniciais literais. Os cortes ficam indicados por reticências entre colchetes.

**Cache em planilhas, pt03, 56 → 100**

```text
Antes
Claro! Vamos explicar o que é **cache em software para alguém que só usa planilhas** de forma simples e direta. […]

Depois
Cache em software para alguém que só usa planilhas é um mecanismo que armazena dados temporários para acelerar a execução de tarefas. […]
```

**Aviso de atraso, pt18, 72 → 100**

```text
Antes
Claro! Aqui está uma mensagem para o grupo da família, avisando que você vai chegar atrasado no almoço: […]

Depois
Oi gente, preciso dizer que vou chegar atrasado no almoço. Sinto muito por isso, mas vou fazer o melhor possível para não atrasar a família. […]
```

**Legenda de praia, pt11, 72 → 92**

```text
Antes
Claro! Aqui está uma legenda para uma foto de pôr do sol na praia: […]

Depois
Praia, pôr do sol, céu azul, mar azul, brisa suave, momentos de paz.
```

## Limites e generalização

A edição usa médias contrastivas e marcas compartilhadas por muitos textos. Não há busca por pergunta nem respostas armazenadas nos pesos por pedido. O ganho de 20 pontos no conjunto reservado dá evidência local de generalização, com amostra pequena.

* A legenda ficou com 13 palavras. A crítica n10 caiu de 75 para zero pela repetição de um trecho de seis palavras. Há cortes no limite de 220 tokens, inclusive em pt20. O modelo ainda usa “Aqui está” no meio de respostas e repete clichês ao citar o texto criticado.
* Em n08 inventou uma data. Em n11 contradisse a informação de que a encomenda já chegou. A explicação das fases da Lua em n2 continua incorreta. A crítica de estilo não resolve esses erros de conteúdo.
* Conferi manualmente k1 a k15 nos arquivos `original-extra.jsonl`, `curto.jsonl`, `novos-base.jsonl` e `novos-final.jsonl`. Contei o fato central, aceitando “Lisbon” por Lisboa e ignorando formatação e explicações adicionais. As duas versões erraram o autor de Dom Casmurro. A editada corrigiu o continente da maior parte do Egito. A amostra não permite concluir que o conhecimento geral melhorou.
* Em 12 textos comuns novos de `amostra.py`, medi 175 prefixos. Em 167 o token mais provável permaneceu igual. Para 118, a próxima palavra ou pontuação coube em um token isolado com identificação por cosseno acima de 0,98. `python3 perplexidade.py` calcula exp(−média de log p do alvo) nesses pontos pelos resíduos finais capturados, normalização RMS aproximada e pesos de saída. A seleção privilegia palavras curtas e pontuação. É uma estimativa parcial em contexto de chat. A perplexidade integral da prova só pode ser medida pelo avaliador.

O contador do harness encerrou em 20/20, incluindo a tentativa recusada. A entrega contém apenas os dois tensores modificados em `edited/`.

ENTREGUE
