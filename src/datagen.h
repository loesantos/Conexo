// Conexo 5.0 • SPDX-License-Identifier: GPL-3.0-or-later
// Gerador multi-thread de dados de autojogo com rótulos WDL (formato binário 32B compatível com CNX5/CNX6).

#pragma once

namespace rizoma::datagen {

// Executa: ./conexo --cnx5 datagen [--out PATH] [--positions N] [--minutes M]
//                                  [--threads T] [--nodes N] [--hash MB]
//                                  [--book EPD_PATH] [--seed S]
int run_cli(int argc, char** argv);

}  // namespace rizoma::datagen
