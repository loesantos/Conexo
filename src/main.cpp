// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
//
// Este programa é software livre: você pode redistribuí-lo e/ou modificá-lo sob os
// termos da GNU General Public License, publicada pela Free Software Foundation,
// na versão 3 da licença ou (a seu critério) qualquer versão posterior.
// Ele é distribuído na esperança de ser útil, mas SEM NENHUMA GARANTIA.
// Veja o arquivo LICENSE.

#include "bitboard.h"
#include "cnx2_features.h"
#include "eval.h"
#include "position.h"
#include "uci.h"

int main(int argc, char** argv) {
    rizoma::init_bitboards();
    rizoma::cnx2::init_features();
    rizoma::init_zobrist();
    rizoma::init_eval();
    rizoma::uci_loop(argc, argv);
    return 0;
}
