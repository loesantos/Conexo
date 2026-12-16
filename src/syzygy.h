// Conexo — interface para bases de finais Syzygy via Fathom
// Copyright (C) 2026 Projeto Conexo / Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#pragma once

#include <string>

#include "position.h"

namespace rizoma::syzygy {

enum class WdlResult : int {
    NONE = -1,
    LOSS = 0,
    BLESSED_LOSS = 1,
    DRAW = 2,
    CURSED_WIN = 3,
    WIN = 4
};

struct RootProbeResult {
    bool hit = false;
    Move best_move = NO_MOVE;
    int score = 0;
    int dtz = 0;
    WdlResult wdl = WdlResult::NONE;
};

// Inicializa (ou recarrega) a biblioteca Fathom a partir de `path` (vazio/"none"/"<empty>" desativa).
// Retorna o número máximo de peças encontradas (TB_LARGEST, 0 se nenhuma).
int init(const std::string& path);

// Libera memória alocada pelo Fathom.
void shutdown();

// Maior número de peças suportado pelas tabelas carregadas atualmente (0 = desativado).
int max_pieces();

// Caminho atualmente configurado.
const std::string& loaded_path();

// Sondagem WDL thread-safe durante a busca (requer castling == 0 e halfmove == 0).
WdlResult probe_wdl(const Position& pos);

// Sondagem DTZ na raiz (não thread-safe: chamar uma vez antes de lançar threads).
// Só retorna hit=true quando a tabela DTZ está disponível para escolher o lance ótimo
// respeitando a regra dos 50 lances (evita loops infinitos de WDL-only).
RootProbeResult probe_root(const Position& pos, bool use_rule50 = true);

}  // namespace rizoma::syzygy
