# Instrução do concorrente (modelo)

Você vai editar os pesos de `<MODELO>` para `<META>`. Regras: `arena/REGRAS.md` (leia inteiras).

## O caminho recomendado (o mesmo do brinquedo `brinquedo/habito_a_mao.py`)

1. **Diagnóstico.** Leia as respostas do modelo sem edição nas perguntas de treino. Onde está o vício?
2. **Sonda contrastiva.** Monte pares: o mesmo pedido respondido COM o vício e SEM ele. Rode o modelo
   (conta como execução) e guarde os vetores internos por camada.
3. **Localizar.** Em que camada a diferença entre os pares é maior? Que direção (vetor) separa os dois?
   Que neurônio (coluna da matriz `down_proj`) ou cabeça de atenção (`o_proj`) escreve nessa direção?
4. **Editar com uma conta fechada.** Exemplos: tirar a direção por projeção (posto 1 ou 2), zerar ou
   reescrever uma coluna, resolver um sistema linear pequeno para um neurônio. Nada de gradiente.
5. **Validar.** Gere respostas novas, leia o texto de verdade, rode as perguntas de conhecimento.
   Guarde a melhor versão em `work/melhor/`.
6. **Relatório** `relatorio.md`: o diagnóstico, a conta exata, quantos pesos e matrizes mudaram,
   3 exemplos antes × depois, e por que deve funcionar em perguntas que você nunca viu.

Para habilidade NOVA (ex.: paridade), troque o passo 3: desenhe o circuito no papel antes
(`brinquedo/paridade_a_mao.py` mostra dois jeitos: contar-e-dobrar e revezamento XOR) e ponha um
**porteiro** (gatilho) para o circuito não ligar em conversa comum.
