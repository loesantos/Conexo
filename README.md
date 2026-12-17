# Conexo 6.0

Motor UCI de xadrez neural em C++17 para CPU (otimizado para **AVX-512 VNNI**), combinando uma **NNUE profunda esparsa treinada em dados próprios com WDL (`CNX6 H1=768`)**, uma **política neural híbrida inspirada em Métodos de Lattice-Boltzmann em meios porosos (`LBM-BounceBack`)** + **DeepSets (`CONEXO2`)**, e busca alfa-beta moderna (**`SearchV6 + SmartTime v2`**).

Os pesos de produção do **Conexo 6.0** acompanham o repositório (~12 MB no total) — basta clonar e compilar para jogar.

---

## Compilação e Execução Rápida

Requer `g++` (ou `clang++`) com suporte a C++17 em Linux (compilação nativa via `-march=native`).

```bash
# Compilação padrão rápida
make -j4

# Compilação otimizada com PGO + LTO (recomendada para força máxima)
make pgo

# Iniciar o Conexo 6.0 em modo UCI (usado por GUIs como PiChess, Cutechess, Arena, etc.)
./iniciar_conexo.sh
```

Para validar integridade, gerador de lances e paridade SIMD bit a bit:

```bash
make test                  # smoke.py (UCI + política) + syzygy_test.py + 20 posições de perft
make tune                  # compila ./conexo_tune (-DTUNE_PARAMS) para sintonização SPSA
./conexo --cnx6 nnuecheck  # 15.278 verificações: acumulador incremental + AVX-512 VNNI vs escalar (0 erros)
./conexo --cnx6 bench 10   # benchmark de nós e NPS

# Opcional: baixar tablebases Syzygy 3-4-5 peças (WDL + DTZ, ~939 MiB -> tools/syzygy/)
python3 train/download_syzygy.py
```

---

## Arquitetura do Conexo 6.0

### 1. Rede de Valor — `CNX6` (`models/conexo6.nnue`, 9,2 MB)
* **Topologia:** `6144 (8 King Buckets + espelhamento horizontal) → 768×2 (Pairwise ReLU×ReLU → 768 uint8) → L2(32, SCReLU) → L3(32, CReLU) → 1 + Skip`, com **8 buckets de saída** por contagem de material (`QA=127, QW=64, SCALE=400`).
* **Kernel C++ de alto desempenho (`src/nnue.cpp`):**
  * **Finny Table** + atualizações incrementais *lazy* (`update_persp` desenrolado 2× com alinhamento de 64 bytes).
  * **NNZ Sparse L2 (estilo Stockfish):** detecta quads de 4 bytes não-nulos via `_mm256_cmpneq_epi32_mask` + tabela *lookup* de 256 entradas, pulando ~60–75% das multiplicações nulas da ativação Pairwise em 4 acumuladores `vpdpbusd` desenrolados.
  * **Camada `L4` em uma única instrução `_mm256_dpbusd_epi32`** sem ida à stack.
* **Treinamento com Dados Próprios + WDL (`train/train_cnx6.py`):**
  * Base própria gerada por `./conexo --cnx5 datagen` (**12,1M posições**, **~49,5% finais**) com **6,11M posições reavaliadas pelo Stockfish 16 (`depth 10`)** preservando o resultado real da partida (**WDL**).
  * Alvo misto `0,75·sigmoid(cp/400) + 0,25·WDL` misturado 50/50 com Lichess + ênfase em finais (`buckets 0..2`) + ranking pareado MultiPV.
  * Validado por **1.120 partidas SPRT** (`5+0.05s`, UHO): **`+21,1 ± 14,6` Elo sobre o `CNX5`** (`LOS = 99,78%`), mantendo exatamente o mesmo NPS.

### 2. Política Neural Híbrida na Raiz — `LBM-BounceBack` + `CONEXO2`
* **`LBM-BounceBack` (`models/lbm_policy.bin`, 1,6 MB):** arquitetura neural original para xadrez inspirada em **Métodos de Lattice-Boltzmann (LBM)** para escoamento em meios porosos — propagação direcional nos 8 raios com **reflexão parcial (*Partial Bounce-Back*)** de estabilidade garantida ($\tau + (1-\tau)|r| < 1$), saltos de cavalo e produto de colisão entre raios opostos ($f_{s,2a} \odot f_{s,2a+1}$). Inferência C++ quantizada `uint8 × int8` em AVX-512 VNNI a **1,72 ms/posição** (detalhes em [Relatorio_LBM_BounceBack.md](Relatorio_LBM_BounceBack.md)).
* **`CONEXO2` DeepSets (`models/policy_v2.txt`, 385 KB):** rede invariante a permutações sobre os lances legais com 128 *features* relacionais/táticas (`128 → 128 + SetPool(max, mean) → 64 → 1`, **0,34 ms/posição**).
* **Fusão híbrida `log_softmax` (`LbmWeight=50`):** **40,95% top-1** e **70,30% top-3** na validação *held-out* de 2.000 posições Stockfish MultiPV (~1,90 ms/posição na raiz, calculada uma única vez e compartilhada entre threads no Lazy SMP).

### 3. Busca & Relógio — `SearchV6` + `SmartTime v2`
* **Geração em estágios (`MovePicker`):** `TT → Good Captures / Queen Promos → Killers / Countermove → Quiets / Underpromos → Bad Captures`, com `is_pseudo_legal()` e cálculo preguiçoso de ameaças (`compute_enemy_threats()`).
* **Heurísticas e podas calibradas:** PVS, tabela de transposição *lockless* XOR 64-bit com `__builtin_prefetch`, Lazy SMP diversificado (1–8 threads), *Continuation History* 1/2/4-ply, *Capture History*, *Threat-Aware LMR*, *Cut-Node LMR*, *ProbCut*, *Razoring*, *Singular / Double / Negative Extensions*, e adaptação online multi-chave (*Pawn / Non-Pawn / Minor Correction History* + *Fast-Weights*).
* **Especialização para finais (`SearchV6`):**
  * **Null-Move Verification** contra *zugzwang* em finais (`<= 1` peça não-peão) e `depth >= 12`.
  * **Consciência de peões passados (`PassedSpan` O(1)):** ordenação, proteção contra podas/LMR e extensão seletiva na 7ª fileira em finais (`<= 12` peças).
  * **Escala de finais teóricos** (bispos de cores opostas, fortalezas sem peões como `KRB/KRN vs KR`, rampa de 50 lances), aplicada na leitura sem acumulação na TT.
* **`SmartTime v2`:** orçamento dinâmico por fase da partida, saída imediata em lance único, e escalonamento por estabilidade de melhor lance (*node fraction* + mudanças de PV) e *falling eval*.
* **Tablebases Syzygy via Fathom (`src/syzygy.cpp`, `src/fathom/`):** sondagem **DTZ na raiz** (retorno imediato do lance ótimo respeitando regra dos 50 lances e repetição) e sondagem **WDL thread-safe** durante a busca (`tbhits` reportados via UCI). Ativado automaticamente em `./iniciar_conexo.sh` quando `tools/syzygy/` está instalado.
* **Infraestrutura de Tuning SPSA (`make tune` + `train/spsa_tune.py`):** 30 parâmetros de busca expostos via `Tune*` no binário dedicado `conexo_tune` (zero overhead em produção via `constexpr SearchParams`), com sintonização noturna automática e validação SPRT em `train/overnight_spsa.sh`.

---

## Resultados e Benchmarks

Medições realizadas em CPU de laptop **Intel Core i5-1035G1** (4C/8T, AVX-512 VNNI).

### Velocidade (PGO + LTO)
* **1 thread (`bench 10`, `CNX6 H1=768`):** ~`680k–760k NPS`
* **4 threads (`bench 11`, `CNX6 H1=768`):** ~`1,80–1,85 MNPS`

### Partidas, SPRT e Disputas Oficiais

| Confronto | Controle | Resultado do Conexo | Registro |
| --- | --- | --- | --- |
| Conexo 4.0 vs **Rizoma 0.9** (100 partidas) | `30+0.3s` | **52.5 / 100** (`+25 =55 -20`, `+17 Elo`) | [disputa_rizoma_20261207_1711](experiments/disputa_rizoma_20261207_1711/resumo.txt) |
| Conexo 5.0 (`SearchV5`) vs **Stockfish 16 (3000 Elo)** (100 partidas) | `30+0.3s` | **55.5 / 100** (`+34 =43 -23`, `+38 Elo` → ~3038) | [disputa_stockfish_20261209_1912](experiments/disputa_stockfish_20261209_1912/resumo.txt) |
| Conexo 5.0 (`SearchV6 + SmartTime v2 + fix TT`) vs **Stockfish 16 (3000 Elo)** (100 partidas) | `30+0.3s` | **67.0 / 100** (`+44 =46 -10`, **`+123 Elo` → ~3123**) | [disputa_stockfish_20261211_1853](experiments/disputa_stockfish_20261211_1853/resumo.txt) |
| **Conexo 6.0 (`CNX6` WDL)** vs **Conexo 5.0 (`CNX5`)** (1.120 partidas, UHO, 1T) | `5+0.05s` | **594.0 / 1.120** (`+367 =454 -299`, **`+21,1 ± 14,6 Elo`**, `LOS 99,78%`) | *SPRT `fastchess`* |
| **Conexo 6.0 SPSA (`SearchParams` sintonizado)** vs **Conexo 6.0** (5.376 partidas, UHO, 1T) | `5+0.05s` | **2.749 / 5.376** (`+1463 =2572 -1341`, **`+7,9 ± 5,9 Elo`**, `LLR +2,95`, `LOS 99,55%`) | *SPRT `fastchess`* |
| **Conexo 6.0 + Syzygy** vs **Stockfish 16 PLENO** (tempo igual, 32 partidas) | `30+0.3s` | **5.0 / 32** (`+0 =10 -22`, 15,6%, **`-293 Elo`** até SF 16 pleno) | [disputa_stockfish_20261216_1528](experiments/disputa_stockfish_20261216_1528/resumo.txt) |
| Conexo 5.0 vs **Stockfish 16 PLENO** (4× vantagem de tempo, 20 partidas UHO, 1T) | `8+0.08` vs `2+0.02` | **4.0 / 20** (`+1 =6 -13`, distância estimada **~380–410 Elo** até SF 16 pleno) | [sf_distance.py](experiments/sf_distance.py) |

---

## Presets, Comandos e Opções UCI

| Comando / Opção | Descrição |
| --- | --- |
| `./iniciar_conexo.sh` / `./conexo --cnx6` | Inicia o **Conexo 6.0** completo (`conexo6.nnue` WDL + híbrido `LBM-BounceBack` + `Policy v2` + `SearchV6` + `SmartTime v2`). |
| `./conexo` | Modo clássico compatível com a linha de base **Conexo 0.1** (`models/value.nnue` + `models/policy.txt`, usado por `tests/smoke.py`). |
| `./conexo --cnx6 datagen ...` | Gerador multi-thread nativo em C++ de posições de autojogo com rótulos WDL (formato binário 32B). |
| `setoption name Threads value N` | Número de threads Lazy SMP (`1..8`). |
| `setoption name Hash value MB` | Tamanho da tabela de transposição (`1..4096` MiB, padrão `64`). |
| `setoption name SyzygyPath value DIR` | Pasta das tablebases Syzygy (`.rtbw`/`.rtbz`); também aceito via `--syzygy DIR`. |
| `setoption name SyzygyProbeDepth / Limit / 50MoveRule` | Profundidade mínima (`1..100`), limite de peças (`0..7`) e regra dos 50 lances nas sondagens Syzygy. |
| `setoption name LbmWeight value W` | Peso do `LBM-BounceBack` na fusão com `CONEXO2` (`0..100`, padrão `50`). |
| `setoption name SearchV6 value true/false` | Liga/desliga `SearchV6` + `SmartTime v2`. |
| `policy` / `eval` / `d` | Inspeciona a política da raiz, avaliação NNUE/clássica ou o tabuleiro atual. |
| `./conexo --cnx6 nnuecheck` | Verifica paridade bit a bit (incremental vs recálculo integral e AVX-512 VNNI vs escalar). |

---

## Estrutura do Projeto

```text
Conexo/
├── src/                        # Motor C++17 (bitboard, datagen, movegen, nnue, lbm_policy, policy, search, syzygy, fathom/, tt, uci)
├── models/                     # Pesos prontos para uso (conexo6.nnue, lbm_policy.bin, policy_v2.txt + baseline v1)
├── train/                      # Pipelines (CNX6 WDL, rescore SF, SPSA tuning, download_syzygy.py, LBM-BounceBack, Policy v2)
├── tests/                      # Suíte de regressão UCI (smoke.py), Syzygy (syzygy_test.py), perft e match_pichess.py
├── experiments/                # Runners SPRT/distância (fastchess), disputas oficiais e PGNs
├── iniciar_conexo.sh           # Lançador padrão do Conexo 6.0 (auto-detecta tools/syzygy/)
├── Makefile                    # Alvos: conexo (padrão), pgo (PGO+LTO), tune (SPSA), test, clean
├── Relatorio_LBM_BounceBack.md # Relatório técnico detalhado da arquitetura LBM-BounceBack
├── Projeto_Conexo_0_2.md       # Documento de arquitetura e plano de evolução do projeto
└── LICENSE                     # GPL-3.0-or-later
```

---

## Créditos e Licença

Distribuído sob a licença **GPL-3.0-or-later** (veja [LICENSE](LICENSE)).  
O núcleo inicial em C++ derivou do **Projeto Rizoma** (GPL-3.0-or-later), evoluindo independentemente para as arquiteturas `CNX2–CNX6`, política `LBM-BounceBack`, `CONEXO2` DeepSets, `SearchV4–V6`, `datagen` nativo e otimizações AVX-512 VNNI/NNZ. A sondagem de tablebases Syzygy utiliza a biblioteca **Fathom** (licença MIT, veja `src/fathom/LICENSE`). Os treinamentos utilizaram avaliações públicas do Lichess / Stockfish e dados próprios de autojogo reavaliados com Stockfish 16.
