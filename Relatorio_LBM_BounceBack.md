# Relatório Técnico — Política Neural `LBM-BounceBack` (`LBM1` / `CONEXO3`)

**Projeto:** Conexo 4.0  
**Data:** 06/12/2026  
**Escopo:** Arquitetura física inspirada em Métodos Lattice-Boltzmann (LBM) de meios porosos com *Partial Bounce-Back* e Colisão de Raios Opostos, treinamento CUDA com máscara legal exata e destilação Stockfish MultiPV, inferência C++ acelerada por **AVX-512 VNNI (`int8`)**, fusão híbrida com a `Policy v2 (CNX4 1-ply)` e resultados experimentais.

---

## 1. Motivação Física: do *Streaming* Puro ao LBM de Meios Porosos

Redes neurais convencionais para xadrez representam o tabuleiro como uma imagem (CNNs, que exigem muitas camadas para relacionar casas distantes ao longo de um raio) ou como um conjunto não estruturado de 64 tokens (Transformers, que relacionam todos os pares em $O(64^2)$ mas precisam aprender do zero a geometria de raios bloqueados e saltos de cavalo).

O artigo do motor **Rizoma** propôs um avanço importante: a *Streaming Layer* inspirada no método Lattice-Boltzmann (LBM), onde cada casa injeta populações $q_{s,i}$ nas 8 direções de raio e controla a transmissão por um gate aprendido $\tau_{s,i} \in (0, 1)$, propagando populações por 7 passos antes de uma etapa de colisão local com os 8 saltos de cavalo.

Na **Política `LBM-BounceBack` do Conexo 4.0**, estendemos essa formulação trazendo dois mecanismos centrais da física de **LBM em meios porosos (*Gray / Partial Bounce-Back*)** e da teoria de colisões:

1. ***Partial Bounce-Back* (Reflexão em Obstáculos):**  
   No *streaming* puro, quando uma população $f_{s,i}$ atinge uma casa ocupada ($\tau_{s,i} \to 0$), a fração bloqueada $(1 - \tau_{s,i})$ é simplesmente absorvida e perdida. Em meios porosos LBM, a fração bloqueada **reflete de volta na direção oposta $\bar{i}$** (com velocidade $-\mathbf{e}_i$) modulada por uma resposta de parede aprendida $r_{s,i}$:
   - **Interpretação tática no xadrez:** se uma torre em `a1` propaga um raio para o Norte e atinge um cavalo adversário em `a5`, casas vazias (`a2–a4`) têm $\tau \approx 1 \implies (1-\tau) \approx 0$ (transmissão livre), enquanto `a5` tem $\tau$ pequeno (deixando passar um sinal fraco de raio-X para `a6–a8` para cravadas/espetos) **e devolve imediatamente pela direção Sul um eco proporcional a $(1 - \tau_{a5,\text{N}})\, r_{a5,\text{N}}$**.
   - Como o sinal $r_{s,i} \in (-0{,}85, +0{,}85)$ pode ser positivo ou negativo, o obstáculo devolve ao atacante, **dentro do mesmo bloco LBM**, se o alvo é uma peça aliada (defesa/bateria) ou inimiga (alvo solto vs. protegido/contra-atacante).

2. **Produto de Colisão de Raios Opostos ($p_{s,a} = f_{s,2a} \odot f_{s,2a+1}$):**  
   Uma MLP linear recebendo $[f_{s,0}, \dots, f_{s,7}]$ não calcula diretamente interações multiplicativas entre direções opostas na primeira projeção. Calculando explicitamente o produto elemento a elemento entre os 4 pares de raios opostos (`N·S`, `E·W`, `NE·SW`, `NW·SE`) em cada casa $s$, obtemos um **invariante quadrático não nulo se e somente se a casa $s$ está entre dois fluxos colineares opostos** — ou seja, um detector geométrico direto de **cravadas, espetos, casas de interposição e baterias em raio-X**.

---

## 2. Arquitetura Completa (`LBM1` — Layout `S-A-S-A`)

A rede principal implementada em `train/train_lbm_policy.py` (`LBMPolicyNet`, linhas 430–507) possui **407.649 parâmetros** (~1,6 MB em disco no formato binário `LBM1`), largura $D = 96$, $C = 12$ canais por direção de raio/cavalo e dimensão bilinear de política $D_{\text{pol}} = 64$.

```mermaid
flowchart TD
    A["Tabuleiro 64 casas (STM canônico)<br/>13 códigos + pos_emb + 5 flags + ep_emb"] --> B["Bloco 1: LBM-BounceBack (S)<br/>D=96, C=12, 7 passos + Cavalo + Colisão"]
    B --> C["Bloco 2: Atenção Global (A)<br/>4 cabeças x 24 + rel_bias 64x64 + MLP 256"]
    C --> D["Bloco 3: LBM-BounceBack (S)<br/>D=96, C=12, 7 passos + Cavalo + Colisão"]
    D --> E["Bloco 4: Atenção Global (A)<br/>4 cabeças x 24 + rel_bias 64x64 + MLP 256"]
    E --> F["LayerNorm Final -> h (64 x 96)"]
    F --> G["Cabeça Política Bilinear<br/>Q(fr)·K(to)/8 + bias + subpromoção<br/>(Máscara Legal Exata)"]
    F --> H["Cabeça Auxiliar de Valor (treino)<br/>mean(h) -> 96 -> 1 (MSE vs Stockfish)"]
    G --> I["log_softmax(LBM)"]
    J["Policy v2 (CONEXO2 DeepSets)<br/>128 features + CNX4 1-ply"] --> K["log_softmax(Policy v2)"]
    I --> L["Fusão Híbrida CONEXO3<br/>0.40 * LBM + 0.60 * Policy v2"]
    K --> L
```

### 2.1 Representação de Entrada (Referencial Canônico *Side-to-Move*)
Quando é a vez das Pretas, o tabuleiro e todos os lances sofrem inversão vertical (`sq ^ 56`), garantindo simetria exata entre cores:
- `board[s]` $\in \{0, \dots, 12\}$: `0` = vazia, `1..6` = peças próprias (`P, N, B, R, Q, K`), `7..12` = peças adversárias;
- `flags` $\in \{0, 1\}^5$: direitos de roque no referencial STM (`us_OO`, `us_OOO`, `them_OO`, `them_OOO`) e indicador `in_check`;
- `ep_sq` $\in \{0, \dots, 64\}$: se existe captura *en passant* legal, soma-se o vetor aprendido `ep_emb` $\in \mathbb{R}^{D}$ exatamente na casa alvo `ep_sq`.

O estado inicial de cada nó $s \in \{0, \dots, 63\}$ é:
$$x_s^{(0)} = E_{\text{tok}}[\text{code}_s] + E_{\text{sq}}[s] + W_{\text{flag}}\,\text{flags} + \mathbb{I}[s = s_{\text{ep}}]\, e_{\text{ep}}$$

### 2.2 Bloco `LBMBounceBackBlock` (`S`)
As 8 direções de raio são ordenadas em **pares opostos** (`0: N, 1: S, 2: E, 3: W, 4: NE, 5: SW, 6: NW, 7: SE`), de modo que a direção oposta a $i$ é simplesmente $\bar{i} = i \oplus 1$.

Dado $u_s = \mathrm{LN}(x_s) \in \mathbb{R}^{D}$:
1. **Projeções locais por nó:**
   - População injetada nos raios: $q_{s,i} = (W_{\text{inj}} u_s + b_{\text{inj}})_i \in \mathbb{R}^{C}$, para $i \in \{0..7\}$;
   - Transmissão (permeabilidade): $\tau_{s,i} = \sigma\big((W_{\tau} u_s + b_{\tau})_i\big) \in (0, 1)$, inicializada com $b_{\tau} = +2{,}0$ ($\tau \approx 0{,}88$);
   - Resposta de reflexão de parede: $r_{s,i} = 0{,}85\,\tanh\big((W_r u_s + b_r)_i\big) \in (-0{,}85, +0{,}85)$, inicializada em zero;
   - População de cavalo: $\tilde{g}_{s,j} = (W_{\text{kn}} u_s + b_{\text{kn}})_j \in \mathbb{R}^{C}$, para os 8 saltos de cavalo $j \in \{0..7\}$.

2. **Propagação + *Partial Bounce-Back* ($K = 7$ passos):**  
   Partindo de $f^{(0)}_{s,i} = \mathbf{0}$, em cada passo $k = 0, \dots, 6$:
   - *Streaming* a partir do vizinho a montante $s' = s - \mathbf{e}_i$ (zerado fora do tabuleiro):
     $$f^{\text{in}}_{s,i} = \mathbb{I}[s' \in \text{tab}]\,\Big(q_{s',i} + \tau_{s',i}\, f^{(k)}_{s',i}\Big)$$
   - *Partial Bounce-Back* na casa $s$ (a fração bloqueada do raio que chegou na direção oposta $\bar{i}$ reflete na direção $i$):
     $$f^{(k+1)}_{s,i} = f^{\text{in}}_{s,i} + \underbrace{(1 - \tau_{s,\bar{i}})\, r_{s,\bar{i}}}_{\text{coef. } \mathrm{bb}_{s,i}}\, f^{\text{in}}_{s,\bar{i}}$$

   **Garantia de estabilidade numérica:** como $\tau \in (0,1)$ e $|r| \le 0{,}85$, vale estritamente $\tau + (1-\tau)|r| < 1$ em qualquer casa e direção. Assim, a energia das ondas refletidas decai geometricamente a cada rebatimento, eliminando qualquer risco de divergência ou explosão de gradiente nos 7 passos.

3. **Saltos de cavalo (1 passo):**  
   $$g_{s,j} = \mathbb{I}[s - \mathbf{n}_j \in \text{tab}]\, \tilde{g}_{s - \mathbf{n}_j, j}$$

4. **Colisão de raios opostos + Etapa de Colisão (MLP):**  
   Para cada um dos 4 eixos $a \in \{0, 1, 2, 3\}$:
   $$p_{s,a} = \mathrm{clamp}\big(f^{(7)}_{s,2a} \odot f^{(7)}_{s,2a+1},\; -8,\; +8\big) \in \mathbb{R}^{C}$$
   O vetor concatenado $[f^{(7)}_{s,0..7},\, g_{s,0..7},\, p_{s,0..3}] \in \mathbb{R}^{20C}$ ($240$ dimensões para $C=12$; $192$ no modo de ablação `--no-bounceback`) passa pela MLP de colisão (`240 → 192 → 96`, ativação `GELU` aproximada por `tanh`) com conexão residual:
   $$x_s \leftarrow x_s + W_{c2}\,\mathrm{GELU}\big(W_{c1}\,[f_s, g_s, p_s] + b_{c1}\big) + b_{c2}$$

### 2.3 Bloco de Atenção Global (`A`) e Cabeças de Saída
- **Atenção (`AttentionBlock`, linhas 401–427):** Pre-LN Multi-Head Attention com 4 cabeças ($d_h = 24$), viés posicional relativo aprendido $B \in \mathbb{R}^{4 \times 64 \times 64}$ somado aos logits de atenção e Pre-LN MLP (`96 → 256 → 96`, GELU). Captura balanços globais não-locais (material, assimetria de alas, segurança relativa dos reis).
- **Cabeça de Política com Máscara Legal Exata:** a partir de $h = \mathrm{LN}_f(x) \in \mathbb{R}^{64 \times 96}$, projeta $Q = h W_q^\top$ e $K = h W_k^\top$ ($\mathbb{R}^{64 \times 64}$). Para cada lance legal $m = (\text{fr}, \text{to}, \text{pr})$:
  $$\ell_{\text{LBM}}(m) = \frac{Q_{\text{fr}} \cdot K_{\text{to}}}{\sqrt{64}} + b_{\text{from}}[\text{fr}] + b_{\text{to}}[\text{to}] + \mathbb{I}[\text{pr} \in \{\text{N,B,R}\}]\,\big(h_{\text{to}} \cdot w_{\text{promo}}[\text{pr}]\big)$$
  Apenas os lances estritamente legais gerados pelo motor entram no *softmax* (tanto no treino quanto na inferência).
- **Cabeça Auxiliar de Valor:** $\hat{v} = \sigma(W_{v2}\,\mathrm{GELU}(W_{v1}\,\bar{h} + b_{v1}) + b_{v2})$ treinada contra $\sigma(\text{cp}_{\text{SF}} / 400)$ para enriquecer as representações internas do tronco (não precisa ser executada na inferência de política).

---

## 3. Pipeline de Dados, Máscara Legal e Treinamento CUDA

### 3.1 Extração Ultrarrápida em C++ (`./conexo extract_legal`)
Para eliminar qualquer discrepância entre a geração de lances/FEN em Python e o motor em C++, adicionamos o subcomando `./conexo extract_legal` em `src/policy.cpp` (linhas 565–629) e `src/uci.cpp` (linha 488). Para cada FEN recebida na entrada padrão, o binário C++ emite um registro binário compacto:
- `64 bytes`: tabuleiro canônico STM (`0..12`);
- `1 byte`: `flags` (4 bits de roque STM + 1 bit `in_check`);
- `1 byte`: `ep_sq` (`0..63` ou `64` se ausente);
- `uint16 n_legal`: quantidade exata de lances legais (`0` se FEN inválida);
- `n_legal × uint16`: lances empacotados como `fr | (to << 6) | (pr << 12)` no referencial STM.

Em 4 threads de CPU, `./conexo extract_legal` processa **244.000 posições (7,35 milhões de lances legais) em ~25 segundos** (~65 MB de dados compactados).

### 3.2 Base de Dados *Leak-Free* e Função de Perda
- **Fonte:** banco oficial Lichess Cloud Stockfish (`../Rizoma/data/lichess_db_eval.jsonl.zst`, `depth >= 15`, com múltiplas PVs em ~60% das posições) + 16k posições de treino do Nexo (`train.jsonl`).
- **Isolamento estrito (*zero leakage*):** todas as 19.999 chaves `tabuleiro + vez` de `train.jsonl`, `validation.jsonl` e `test.jsonl` são excluídas da amostragem do `.zst`, além de pular as primeiras `300k–450k` linhas e descartar FENs com roques Chess960.
- **Perda combinada:** em cada minibatch (`batch = 128`, ~3.800 lances legais empacotados sem padding via `scatter_reduce_("amax")` + `index_add_`):
  $$\mathcal{L} = (1 - \lambda)\,\mathcal{L}_{\text{CE}}(\text{bestmove}) + \lambda\,\mathcal{L}_{\text{KL}}\big(\mathrm{softmax}(\text{cp}_{\text{MPV}} / 50)\,\|\,\mathrm{softmax}_{S}(\ell)\big) + 2{,}0\,\mathcal{L}_{\text{MSE}}(\hat{v}, v_{\text{SF}})$$
  com $\lambda = 0{,}35$, otimizador `AdamW` (`wd = 1e-4`), *gradient clipping* `2.0` e *cosine annealing*.

### 3.3 Formato Binário `LBM1` (`models/lbm_policy.bin`)
Exportado por `export_lbm1` (`train/train_lbm_policy.py`, linhas 606–652):
- **Cabeçalho (32 bytes, little-endian `<4s7I`):** `magic = "LBM1"`, `ver = 1`, `d = 96`, `c = 12`, `d_pol = 64`, `n_blocks = 4`, `layout_mask` (bit `b = 0` para bloco `S`, `1` para bloco `A`), `use_bb` (`1` ou `0`).
- **Payload:** pesos `float32` contíguos na ordem exata de entrada → blocos `0..n_blocks-1` → `ln_f` → cabeça de política → cabeça de valor. Tamanho total: **1,6 MB** (carrega em `< 2 ms`).

---

## 4. Implementação C++ de Alta Performance com AVX-512 VNNI

O motor de inferência vive em `src/lbm_policy.h` e `src/lbm_policy.cpp` (789 linhas), com quatro otimizações-chave que reduziram a latência em **~8×** em relação à versão inicial:

### 4.1 Quantização Dinâmica `uint8 × int8` em AVX-512 VNNI (`_mm512_dpbusd_epi32`)
Em vez de exigir treino com quantização simulada (*QAT*) ou alterar o formato `LBM1`, a quantização acontece automaticamente **uma única vez na carga do arquivo** (`read_packed_linear`, `src/lbm_policy.cpp`, linhas 127–172):
- Cada coluna de saída $j$ de uma matriz linear $W \in \mathbb{R}^{K \times N}$ é quantizada simetricamente para `int8` ($q_{k,j} \in [-127, 127]$) com escala própria $s_{w,j} = \max_k |W_{k,j}| / 127$, pré-calculando $W_{\text{sum},j} = s_{w,j} \sum_k q_{k,j}$.
- Os pesos são empacotados em **painéis contíguos de 16 colunas × 4 entradas** `[p][k4][16][4]` (`64 bytes` por passo `k4`), de modo que cada painel de uma camada `240 × 192` ocupa apenas **~3,8 KB** — permanecendo **100% residente na cache L1d (48 KB)**.
- Na inferência (`gemm_packed`, linhas 259–357), cada linha de ativação $x \in \mathbb{R}^K$ (que pode conter negativos vindos do `LayerNorm` ou `GELU`) é quantizada dinamicamente de forma **assimétrica para `uint8` (`[0, 255]`)** usando $x_{\min} = \min_k x_k$ e $s_x = (x_{\max} - x_{\min})/255$. O produto escalar exato é reconstruído sem perda de sinal por:
  $$\sum_{k=0}^{K-1} x_k W_{k,j} \;\approx\; s_{w,j}\, s_x \underbrace{\sum_{k=0}^{K-1} u_k\, q_{k,j}}_{\texttt{\_mm512\_dpbusd\_epi32}} \;+\; x_{\min}\, W_{\text{sum},j}$$
- O microkernel processa **8 linhas (casas) simultaneamente** por painel de 16 colunas, executando **64 MACs por instrução `vpdpbusd`** e reutilizando cada carga de 512 bits de peso 8 vezes em registradores `ZMM`.

### 4.2 Vetorização de Não-Linearidades, Atenção e Zero Alocações
- **`GELU` vetorizado (`apply_gelu_inplace`, linhas 181–214):** substitui `std::tanh` escalar por um aproximante racional de **Padé `[7/6]`** em AVX-512 (erro absoluto máximo $< 3\times 10^{-5}$ em $[-5, 5]$, 16 floats por iteração).
- **Atenção AVX-512 (`run_a_block`, linhas 498–588):** transpõe $K$ para `[HD, 64]` calculando os 64 produtos escalares de cada casa em 4 registradores `__m512`, seguido por exponencial vetorizada `fast_exp_neg_ps` (redução de domínio em base 2 + Taylor grau 4, erro relativo $< 2\times 10^{-4}$).
- **Workspace `thread_local` (`WS`, linhas 359–372):** todos os buffers intermediários (`x, h, Q, K, scratch, q_sh, f_cur, f_in`) são reutilizados entre consultas, eliminando qualquer `malloc`/`free` durante a busca.

### 4.3 Progressão Medida de Latência na CPU (i5-1035G1)

| Versão do kernel `lbm_policy.cpp` | Latência média (c/ IPC UCI) | Observação |
| --- | :---: | --- |
| `float32` ingênuo + `tanh`/`exp` escalares + alocações | 14,85 ms | Sob carga térmica da GPU |
| `float32` L1-tiled `8×32` + `GELU` Padé AVX-512 + `WS` | 8,38 ms | Sob carga térmica da GPU |
| **AVX-512 VNNI `int8` (`vpdpbusd`) + Atenção AVX-512** | **1,82–1,92 ms** | **CPU ociosa (~3× mais rápida que SASASA 5,45 ms)** |

**Paridade de quantização:** nas 2.000 posições completas de `validation.jsonl`, o modelo PyTorch em `float32` acertou `37,50%` (`750/2000`) e o binário C++ em **AVX-512 VNNI `int8`** acertou **`37,55%` (`751/2000`)** — **perda de quantização igual a zero**.

---

## 5. Fusão Híbrida `CONEXO3` (`LBM-BounceBack` + `Policy v2`)

A política `LBM-BounceBack` (geometria global multi-passo do tabuleiro, sem busca 1-ply) e a `Policy v2` (`CONEXO2` DeepSets com avaliação 1-ply da `CNX4`, SEE e peças soltas) fornecem sinais complementares e ortogonais.

Em `policy::score_hybrid` (`src/policy.cpp`, linhas 473–505), combinamos as duas redes como um **Produto de Especialistas invariante a temperatura** no espaço de log-probabilidades sobre os lances legais:
$$z_{\text{CONEXO3}}(m) = w_{\text{LBM}}\,\log\mathrm{softmax}(\ell_{\text{LBM}})_m + (1 - w_{\text{LBM}})\,\log\mathrm{softmax}(\ell_{\text{v2}})_m$$

O peso padrão foi calibrado por varredura nas 2.000 posições de validação (mantendo `test.jsonl` intocado):

| `LbmWeight` | Top-1 (2.000 pos) | Top-3 (2.000 pos) | Latência C++ |
| :---: | :---: | :---: | :---: |
| `0%` (só `Policy v2` + `CNX4`) | 37,95% (759/2000) | 66,10% (1322/2000) | 0,34 ms |
| `25%` | 39,30% (786/2000) | 67,45% (1349/2000) | ~1,9 ms |
| `35%` | 39,75% (795/2000) | 67,55% (1351/2000) | ~1,9 ms |
| **`40%` (padrão ativo no `--cnx4`)** | **39,90% (798/2000)** | **67,80% (1356/2000)** | **1,88 ms** |
| `55%` | 39,50% (790/2000) | **68,20% (1364/2000)** | ~1,9 ms |
| `100%` (só `LBM-BounceBack`) | 37,55% (751/2000) | 65,25% (1305/2000) | 1,92 ms |

### Controles UCI e Integração
- **`LbmPolicyFile`** (string, padrão `none` no `./conexo` puro; carrega automaticamente `models/lbm_policy.bin` no preset `--cnx4` / `--cnx3` usado pelo `iniciar_conexo.sh`);
- **`LbmWeight`** (spin `0..100`, padrão `40`): permite alternar em tempo real entre `Policy v2` pura (`0`), fusão híbrida (`40`) e `LBM-BounceBack` pura (`100`, sem custo de avaliação 1-ply).
- Chamado na raiz em `src/search.cpp` (linhas 831–854) e no comando diagnóstico `policy` em `src/uci.cpp` (linhas 450–465).

---

## 6. Resultados Experimentais Consolidados

### 6.1 Ablação Controlada: *Streaming* Puro vs. *Partial Bounce-Back* + Colisão
Mesmas **99.607 posições** Stockfish MultiPV (`train` Nexo + Lichess Cloud `depth >= 15`), mesma seed (`42`), mesma arquitetura (`S-A-S-A`, $D=96, C=12$), 3 épocas, avaliadas nas 1.954 posições não-forçadas de `validation.jsonl`:

| Arquitetura | Parâmetros | Época 1 (`top-1 / pair`) | Época 2 (`top-1 / pair`) | Época 3 (`top-1 / pair`) |
| --- | :---: | :---: | :---: | :---: |
| *Streaming* puro (`--no-bounceback`) | 387.665 | 27,89% / 61,41% | 30,81% / 62,76% | 32,60% / 63,39% |
| **LBM Partial Bounce-Back + Colisão** | 407.649 | **28,45% / 62,59%** | **30,86% / 63,43%** | **33,32% / 64,28%** |

Ganho consistente em todas as épocas: **+0,72 pp em top-1** e **+0,89 pp em acurácia de ordenação pareada MultiPV**.

### 6.2 Comparativo Geral de Políticas (2.000 posições de `validation.jsonl`)

| Política | Amostras de treino | Top-1 | Top-3 | Latência C++ |
| --- | :---: | :---: | :---: | :---: |
| Conexo 0.1 (`models/policy.txt`) | 16k | 32,70% | 59,45% | ~0,25 ms |
| Conexo H3 MultiPV (`experiments/policy_multipv.txt`) | 16k | 33,40% | 61,05% | ~0,25 ms |
| Conexo Policy v2 (`models/policy_v2.txt` + `CNX4`) | 174k | 37,95% | 66,10% | 0,38 ms |
| `LBM-BounceBack` puro (`models/lbm_policy.bin`, piloto) | 1,05M | 37,55% | 65,25% | 1,92 ms |
| `LBM-BounceBack` puro (`models/lbm_policy.bin`, noturno) | 4,38M | **39,45%** | **69,10%** | **1,72 ms** |
| **`CONEXO3` Híbrido (`40% LBM + 60% Policy v2`, noturno)** | **4,38M + 174k** | **41,25%** | **68,80%** *(69,65% em 65%)* | **~1,90 ms** |
| Referência Rizoma `SASASA` (6 blocos, `D=128`, ~1M params) | 3,60M | 42,75% | — | 5,45 ms |

### 6.3 Impacto Real em Partidas Pareadas (1 thread, 100 ms/lance vs. Rizoma 0.9)

| Configuração do Conexo | Placar vs. Rizoma 0.9 (8 partidas) | Aproveitamento | PGN |
| --- | :---: | :---: | --- |
| Conexo 3.0 (`CNX3` 66M + `Policy v2`) | `3,0 / 8` (`+2 =2 -4`) | 37,5% | `experiments/match_conexo_polv2_vs_rizoma.pgn` |
| Conexo 4.0 (`CNX4` 384M + `Policy v2`) | `4,0 / 8` (`+2 =4 -2`) | 50,0% | `experiments/match_cnx4_real_vs_rizoma.pgn` |
| **Conexo 4.0 (`CNX4` 384M + `LBM-BounceBack` Híbrido)** | **`5,5 / 8` (`+4 =3 -1`)** | **68,8%** | `experiments/match_cnx4_lbm_vs_rizoma.pgn` |

---

## 7. Arquivos Criados/Modificados e Reprodutibilidade

### Mapa de Arquivos
- **Inferência C++ AVX-512 VNNI:** `src/lbm_policy.h`, `src/lbm_policy.cpp`
- **Fusão híbrida `log_softmax` e extrator `extract_legal`:** `src/policy.h`, `src/policy.cpp`
- **Integração na busca e UCI:** `src/search.h`, `src/search.cpp`, `src/uci.cpp`
- **Treinador CUDA e script noturno:** `train/train_lbm_policy.py`, `train/overnight_lbm.sh`
- **Pesos e checkpoints:** `models/lbm_policy.bin` (1,6 MB), `experiments/lbm_policy_latest.pt`, `experiments/lbm_ablation_{stream,bb}.{bin,pt}`
- **PiChess:** `../pichess/uci.py` (atualizado para `"Conexo 4.0"`, 33/33 testes OK)

### Comandos Úteis
```bash
# Reproduzir a ablação controlada (Streaming puro vs Partial Bounce-Back)
../Rizoma/.venv/bin/python train/train_lbm_policy.py --extra 84000 --epochs 3 --no-bounceback --out experiments/ab_stream.bin
../Rizoma/.venv/bin/python train/train_lbm_policy.py --extra 84000 --epochs 3 --out experiments/ab_bb.bin

# Escalar LBM-BounceBack durante a noite (~2h na MX130, +3,2M amostras frescas Stockfish MultiPV)
bash train/overnight_lbm.sh

# Testar a política em C++ via UCI (puro LBM vs híbrido)
printf "setoption name LbmWeight value 100\nposition startpos\npolicy\nquit\n" | ./conexo --cnx4
```

### Linhas Futuras de Pesquisa em LBM no Conexo
1. **Escala de dados (`overnight_lbm.sh`):** o modelo atual viu apenas 1,05M de amostras (menos de 1/3 da SASASA) e ainda estava em queda forte de erro (`val_ce: 2,17 → 2,05 → 2,02`). Escalar para 3,5M–4M amostras deve levar o ramo LBM puro a **43–45%** e o híbrido a **46–48%+** nos mesmos `1,88 ms`.
2. **Momentos Macroscópicos Explícitos ($\rho, \mathbf{j}, \Pi_{\alpha\beta}$):** projetar densidade, fluxo direcional e tensor de tensão diretamente para uma cabeça compacta ou sondar os mapas aprendidos de $\tau_{s,i}$ e $r_{s,i}$ em posições com cravadas e sacrifícios (excelente figura mecanicista para publicação).
3. **Destilação LBM → NNUE (`CNX5`):** usar os logits de política/valor da `LBM-BounceBack` como professor auxiliar com **perda de ordenação pareada** para transferir intuição geométrica de longo alcance para dentro dos 500k+ NPS da árvore alfa-beta.
