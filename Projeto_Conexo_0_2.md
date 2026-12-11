# Projeto Conexo 0.2
## Tempo de busca, reanálise de lances e treinamento com múltiplas variantes

**Proposta para implementação futura · 4 de dezembro de 2026**

**Objetivo.** Aumentar a força do Conexo no controle de tempo usado no PiChess, inicialmente 100 ms por lance em CPU. A questão central é como aproveitar o julgamento da política neural quando ela identifica um lance promissor que a busca acaba descartando. O projeto começa com os pesos da versão 0.1 e investiga o treinamento em uma etapa posterior.

| Hipótese | Mudança proposta | Observação que a sustentaria |
|---|---|---|
| H1. O controle de tempo encerra algumas buscas cedo demais. | Ajustar a margem de tempo e estimar o custo da próxima profundidade. | Mais iterações úteis concluídas e melhor desempenho em partidas, dentro do mesmo tempo solicitado. |
| H2. Alguns favoritos neurais perdem prioridade após uma busca que produziu apenas um limite para sua avaliação. | Reexaminar seletivamente esses candidatos, com orçamento explícito. | A reanálise corrige escolhas com frequência suficiente para compensar o custo de examinar menos nós em outros ramos. |
| H3. Uma política treinada com as avaliações de várias alternativas ordena melhor os lances. | Usar as diferenças de avaliação disponíveis nos dados MultiPV. | Menor perda de qualidade nos lances escolhidos e benefício que persiste quando a busca está ligada. |

## 1. Ponto de partida

A versão 0.1 combina a avaliação NNUE do Rizoma com uma política própria de 2.496 parâmetros. A política examina os lances legais na raiz. A busca PVS usa essas notas para ordená-los, dando prioridade ao lance já registrado na tabela de transposição. No aprofundamento iterativo, um favorito neural pode, portanto, deixar de ser o primeiro lance examinado.

| Medição da versão 0.1 | Resultado |
|---|---|
| Política isolada, 2.000 posições de validação | Conexo 32,70% de top-1 e 60,80% de top-3. Rizoma 42,75% e 72,35%, respectivamente. |
| Tempo médio da consulta de política, incluindo comunicação | 0,171 ms no Conexo e 5,450 ms no Rizoma. |
| Busca de 4.096 nós, 256 posições | A política ligada acertou o primeiro lance do professor 130 vezes, contra 125 com ela desligada. |
| Confronto anterior, quatro aberturas com cores invertidas | Conexo 0.1 marcou 2,5/8 contra Rizoma 0.9, com cinco empates e três derrotas. |
| Tempo solicitado de 100 ms, diagnóstico anterior de 39 posições | Mediana observada de 62,8 ms entre o comando de busca e a resposta. |

Os dados de política, ablação e partidas estão em [policies.json](experiments/policies.json), [ablation.json](experiments/ablation.json) e [rizoma_100ms.pgn](experiments/rizoma_100ms.pgn). A medição de latência é uma referência a repetir no início do projeto.

### Três posições para explicar o comportamento

As avaliações da tabela vêm da análise exploratória anterior com Stockfish 16, a 100 mil nós por consulta, em peões, do ponto de vista do Conexo. As três posições foram selecionadas depois das derrotas. Servem para acompanhar variantes e testar explicações. A avaliação de força usará outras aberturas.

| Partida e posição antes do lance | Lance jogado | Alternativa | Ordem da alternativa na política | Avaliação do jogado / da alternativa |
|---|---|---|---:|---:|
| 3, brancas no lance 44 | d5 | Rxe3 | 1º de 23 | −1,75 / −0,23 |
| 5, brancas no lance 75 | Rf6 | Bxc6 | 1º de 21 | −3,31 / −0,03 |
| 8, pretas no lance 23 | Qd7 | Nxe1 | 2º de 36 | −2,40 / −0,57 |

Começar pela **partida 5**. No diagnóstico anterior, com a tabela limpa no início de cada busca, o Conexo escolheu Re5 a 100 ms, Rf3 a 500 ms e Rf7 a 1.500 ms. A rede preferia Bxc6. As três alternativas da tabela são capturas, e a redução de lances tardios na raiz da versão 0.1 se aplica a lances silenciosos. Portanto, é importante identificar a resposta das pretas e a profundidade em que as avaliações se separam antes de atribuir o fenômeno a uma redução.

| Caso | FEN | Lance jogado / candidato em UCI |
|---|---|---|
| 3 | `4r3/5p2/2b4k/2N5/p2P1P2/R3p3/4K2P/8 w - - 0 44` | `d4d5` / `a3e3` |
| 5 | `8/1p6/p1b5/P2B1R2/1kP5/8/7r/1K6 w - - 19 75` | `f5f6` / `d5c6` |
| 8 | `3q1bk1/1p3p1p/3p2p1/1N1P4/P1p2P1r/3n3P/1P1Q2P1/4RRK1 b - - 0 23` | `d8d7` / `d3e1` |

Usar a FEN para isolar cada posição. Para reproduzir o contexto de jogo, reconstruir os lances a partir do PGN e distinguir histórico de repetições, tabela limpa e tabela aquecida pelas buscas anteriores. Essas condições podem mudar a decisão sob tempo curto.

## 2. H1 — Aproveitamento do tempo por lance

**Comportamento atual.** Para `go movetime T`, o código subtrai 25 ms e, ao fim de cada iteração, encerra se o tempo decorrido ultrapassou 60% do orçamento interno. Com T = 100 ms, o limite interno é 75 ms e a decisão de encerrar pode ocorrer a partir de 45 ms. A profundidade concluída no intervalo restante depende da posição.

**Proposta de implementação.**

1. Medir todo o trabalho da busca a partir do recebimento do comando UCI, incluindo preparação da posição e política. Usar relógio monotônico. Separar o instante limite de devolução da decisão de iniciar uma nova profundidade.
2. Para o primeiro protótipo, experimentar uma reserva de 5% de T, limitada inicialmente à faixa de 1 a 10 ms, garantindo ao menos um lance legal nos orçamentos mínimos. Calibrar a reserva pelas latências observadas no laptop, inclusive nos casos mais lentos.
3. Registrar a duração das duas últimas iterações completas, incluindo as novas tentativas exigidas pela janela de aspiração. Estimar o custo da próxima pela duração da última multiplicada pela razão entre as duas, limitada inicialmente à faixa de 1,2 a 4. Enquanto as medições forem insuficientes ou inferiores à resolução do cronômetro, usar uma fração conservadora do orçamento. Os valores numéricos são pontos de partida para o piloto.
4. Iniciar a próxima profundidade quando a estimativa couber no tempo restante. Quando ela já não couber, devolver o melhor resultado completo ou, com H2 habilitada, usar parte do saldo para uma reanálise. Em todo o percurso, o primeiro limite atingido entre tempo, nós e interrupção externa encerra o trabalho.
5. Introduzir a previsão primeiro no modo de tempo fixo usado pelo PiChess. Para partidas com relógio e incremento, validar separadamente a alocação por lance, inclusive quando restam poucos segundos. Nos modos de profundidade ou nós fixos, testar que a opção de relógio, isoladamente, reproduz as escolhas do controle.

**Verificação.** Medir, com processos já carregados, a latência externa mediana, P95, P99 e máximo, a fração de respostas acima de T, os nós e a última profundidade completa. Ensaiar inicialmente 20, 50, 100 e 500 ms, em posições de diferentes fases. Registrar também a latência de `stop`. Uma política que consome mais tempo e interrompe mais iterações pode elevar os nós visitados sem melhorar a decisão.

## 3. H2 — Reanálise dos favoritos neurais

**Questão técnica.** No PVS, uma janela estreita pergunta se o candidato supera o melhor valor corrente. Quando ele falha por baixo, o resultado pode ser apenas um limite superior. Em uma busca exata à mesma profundidade, um limite superior já inferior ao valor do líder é suficiente para descartá-lo. O ganho hipotético aqui vem da seletividade do motor, das reduções e das variantes diferentes que uma busca de janela completa pode explorar. A instrumentação precisa mostrar se o desacordo tem essa origem.

**Diagnóstico por candidato.** Em modo de análise, registrar ao fim de cada profundidade completa o lance, sua ordem neural e sua ordem efetiva, profundidade pedida e pesquisada, janela usada, valor e tipo de retorno (exato, limite superior ou inferior), nós, primeira resposta adversária e variante principal quando disponível. Registrar separadamente as tentativas de aspiração que falharam e as buscas interrompidas. Comparar os valores na perspectiva do jogador da raiz. Para a partida 5, construir uma tabela por profundidade para Bxc6 e o melhor lance de torre. Comparar também a avaliação estática e a busca de capturas ao final das variantes em que eles se separam.

**Regra inicial.** Considerar os dois primeiros lances da política. Um candidato torna-se elegível se divergir do vencedor por duas profundidades completas consecutivas e se a última avaliação disponível for um limite obtido em janela estreita ou em profundidade reduzida. Reexaminar no máximo um candidato por jogada, priorizando o de maior nota neural. Executar a partir da posição após o lance real, com janela completa e profundidade correspondente à última iteração concluída. Usar o mesmo referencial de profundidade, xeques e distância de mate para comparar com o líder.

**Orçamento e decisão.** Para o piloto, limitar a reanálise a 15% do orçamento de busca e ao saldo efetivamente disponível, valendo o menor dos dois. Com nós fixos, esses nós saem do mesmo total e precisam ser reservados antes de esgotá-lo. Com relógio, o limite original continua valendo inclusive com H1 desligada. Comparar a pontuação completa do candidato com a pontuação completa do líder à mesma profundidade. Trocar a escolha apenas se o candidato superar o líder. Em empate, reanálise incompleta, interrupção ou profundidades incomparáveis, devolver o resultado principal já concluído. Publicar lance, avaliação e variante principal da mesma busca.

**Integridade.** Implementar a verificação de um lance específico no ramo filho. Gravar na tabela de transposição apenas limites válidos para o nó efetivamente pesquisado. Um resultado obtido ao restringir os lances da raiz não pode ser armazenado como valor exato da raiz inteira. Os contadores devem distinguir elegibilidade, reanálises iniciadas e concluídas, mudanças de decisão e custo. Conferir que a posição e seu acumulador NNUE são restaurados após cada tentativa.

**Interpretação.** Se a janela completa continuar preferindo a torre na partida 5, seguir a variante e localizar a primeira resposta adversária na qual Conexo e Stockfish divergem. Isso permite distinguir, por exemplo, um problema de horizonte de uma posição quieta sistematicamente mal avaliada. Forçar Bxc6 apenas porque ele aparece no diagnóstico eliminaria o valor desse teste.

## 4. H3 — Treinamento da política com múltiplas variantes

O treinador da versão 0.1 usa um único lance-alvo por posição. Das 16.000 posições de treino, 6.135 têm mais de uma alternativa pontuada. Em 3.085, as duas primeiras avaliações em centipeões diferem em até 20 cp. É possível aproveitar essa informação com a mesma arquitetura 76 → 32 → 1 e a mesma NNUE.

**Objetivo proposto.** Para uma posição, sejam A os lances legais, S os lances com avaliação numérica conhecida, b o melhor lance do professor, z a saída da política e s a avaliação do professor em centipeões. Usar a perda atual sobre A e acrescentar uma perda que ordena os lances conhecidos em S:

```text
L_principal = −log softmax_A(z)[b]
q(m)        = softmax_S(s/T)[m]
L_multi     = −Σ_{m em S} q(m) log softmax_S(z)[m]
L           = (1 − λ) L_principal + λ L_multi
```

Começar com T = 50 cp e λ = 0,5 nas posições com pelo menos duas variantes comparáveis em centipeões. Duas alternativas separadas por 10 cp têm razão de pesos exp(10/50) ≈ 1,22. Para posições com uma só variante ou com avaliações de mate, usar inicialmente a perda principal. A importação do Nexo já expressa o campo `cp` do ponto de vista de quem joga. Verificar a convenção com exemplos das duas cores e tratar `kind=mate` separadamente. O conjunto S exclui os lances sem pontuação do professor. A perda principal continua exercendo pressão sobre a distribuição de todos os lances legais.

**Dados e controle.** O extrator atual devolve as entradas na ordem do gerador C++ e o índice de um único alvo. Para associar scores e lances, exportar a identidade de cada lance, inclusive a peça da promoção, ou efetuar o alinhamento equivalente dentro do extrator. Testar o alinhamento com as listas do professor embaralhadas. Treinar os controles de alvo único e MultiPV com as mesmas partições, sementes, épocas e arquitetura. Selecionar os pesos por uma métrica comum definida antes do treino. Usar a validação para as escolhas de T e λ e uma amostra independente para confirmar a configuração escolhida.

**Métricas.** Medir top-1, top-3, concordância na ordenação de pares e perda em centipeões em relação à melhor alternativa conhecida. Para a última medida, publicar a fração de escolhas cobertas pelo MultiPV e comparar também no subconjunto coberto por ambas as políticas. Se a cobertura for baixa, pontuar uma amostra fixa dos lances ausentes com o mesmo professor e orçamento. Por fim, comparar os pesos antigos e novos dentro da configuração de busca escolhida, em partidas pareadas.

## 5. Experimento principal e decisão de versão

O primeiro experimento terá desenho fatorial 2 × 2. As quatro configurações usarão os pesos da versão 0.1, inclusive a política de ordenação da raiz.

| Configuração | Relógio | Reanálise | Comparação de interesse |
|---|---|---|---|
| A | Atual | Desligada | Referência. Conferir equivalência com a versão 0.1 em buscas determinísticas. |
| B | Novo | Desligada | B contra A mede o efeito do relógio. |
| C | Atual | Ligada | C contra A mede o efeito da reanálise sob o relógio original. |
| D | Novo | Ligada | D contra B mede o acréscimo da reanálise sob o novo relógio. D contra C mede o acréscimo do relógio com reanálise. |

**Ordem de execução proposta.**

1. **Instrumentar e reproduzir.** Registrar identificação do binário e dos pesos, opções UCI, compilador, CPU, aberturas, sementes e controles de recursos. Reproduzir os três diagnósticos e os ensaios de referência. Manter a instrumentação detalhada desligada nas partidas cronometradas.
2. **Isolar mecanismos.** Comparar A e C com teto idêntico de nós nas 256 posições do ensaio anterior. A e B devem coincidir nesse modo. A 100 ms, medir as quatro configurações nas mesmas posições, alternando a ordem de execução. Registrar qualidade, tempo efetivo, profundidade e custo da reanálise. Usar esses dados para fixar os parâmetros do piloto.
3. **Disputar partidas.** Como piloto, usar 12 novas aberturas e seis confrontos entre as quatro configurações, com cores invertidas. São 144 partidas a 100 ms por lance, uma thread e 64 MiB de hash por motor. Alternar a ordem dos confrontos e reiniciar o estado de jogo entre partidas. Guardar PGNs, resultados terminais e tempos observados. As quatro aberturas e as três posições do diagnóstico ficam fora desse conjunto.
4. **Confirmar a escolha.** Em uma lista distinta de aberturas, enfrentar a configuração selecionada contra A. Fixar a lista e o número de pares antes do confronto, dimensionando a amostra conforme a variação entre pares vista no piloto e o ganho mínimo de interesse. O indicador principal é a fração de pontos nas partidas. Calcular intervalo de 95% por reamostragem dos pares de abertura, preservando as duas cores. Proceder da mesma forma para comparar pesos após H3. O Rizoma pode entrar como referência externa adicional.
5. **Decidir.** Preferir a configuração mais simples que respeite o orçamento e demonstre ganho de força no confronto de confirmação. Se o intervalo incluir 50%, registrar a incerteza e manter a candidata disponível como opção experimental. Se uma mudança elevar o top-1 e piorar a pontuação em partidas, documentar a divergência. Para adoção, verificar também legalidade de todos os lances, posições terminais, perft, integridade do acumulador, resposta única a `stop` e ausência de agravamento sistemático dos estouros de prazo.

## 6. Entregas da futura implementação

| Etapa | Ponto de partida em Conexo | Entrega verificável |
|---|---|---|
| Diagnóstico | `src/search.cpp`, `src/search.h`, `src/uci.cpp` | Traço opcional da raiz por profundidade e reprodução dos três casos pelo PGN. |
| Relógio e reanálise | Aprofundamento iterativo, busca PVS e tratamento de limites nos mesmos arquivos | Duas opções UCI independentes, configurações A–D e testes de interrupção, orçamento e equivalência com ambas desligadas. |
| Experimentos | `experiments/ablation.py`, `tests/match_pichess.py`, `tests/smoke.py` | Resultados por posição, PGNs por confronto, latências, análise pareada e decisão registrada. |
| Treino MultiPV | `train/train.py`, extrator em `src/policy.cpp`, dados existentes do Nexo | Extrator com correspondência lance–score verificada, pesos alternativos identificados por hash, métricas de cobertura e comparação em partidas. |

O primeiro marco é conseguir explicar, profundidade por profundidade, por que o Conexo abandona Bxc6. O segundo é verificar, em posições que não participaram desse diagnóstico, se a mesma intervenção o ajuda a jogar melhor.
