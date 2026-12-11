// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Protocolo UCI.

#pragma once

#include <string>

namespace rizoma {

constexpr const char* ENGINE_NAME = "Conexo 0.1";
constexpr const char* ENGINE_AUTHOR = "Projeto Conexo e Projeto Rizoma";

// Escreve uma linha completa na saída padrão, com segurança entre threads.
void sync_print(const std::string& line);

void uci_loop(int argc, char** argv);

}  // namespace rizoma
