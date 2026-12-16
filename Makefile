CXX ?= g++
CC ?= gcc
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra -Isrc/fathom
CFLAGS ?= -O3 -march=native -std=c11 -DTB_NO_HELPER_API -Isrc/fathom -Wno-unused-function -Wno-sign-compare -Wno-unused-parameter
SRC := $(wildcard src/*.cpp)
OBJ := $(patsubst src/%.cpp,build/%.o,$(SRC)) build/tbprobe.o
TUNE_OBJ := $(patsubst src/%.cpp,build_tune/%.o,$(SRC)) build_tune/tbprobe.o
PGO_DIR := build/pgo
PGO_FLAGS := -flto=auto -fprofile-correction

conexo: $(OBJ)
	$(CXX) $(LDFLAGS) $(OBJ) -pthread -o $@

conexo_tune: $(TUNE_OBJ)
	$(CXX) $(LDFLAGS) -flto=auto $(TUNE_OBJ) -pthread -o $@

build/libcnx2_fe.so: train/cnx2_pybridge.cpp src/cnx2_features.cpp src/bitboard.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc -shared -fPIC -pthread $^ -o $@

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -pthread -MMD -MP -c $< -o $@

build/tbprobe.o: src/fathom/tbprobe.c src/fathom/tbchess.c src/fathom/tbprobe.h src/fathom/tbconfig.h
	@mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -pthread -c $< -o $@

build_tune/%.o: src/%.cpp
	@mkdir -p build_tune
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DTUNE_PARAMS -flto=auto -pthread -MMD -MP -c $< -o $@

build_tune/tbprobe.o: src/fathom/tbprobe.c src/fathom/tbchess.c src/fathom/tbprobe.h src/fathom/tbconfig.h
	@mkdir -p build_tune
	$(CC) $(CPPFLAGS) $(CFLAGS) -flto=auto -pthread -c $< -o $@

-include $(OBJ:.o=.d)
-include $(TUNE_OBJ:.o=.d)

.PHONY: pgo tune test clean
tune: conexo_tune

pgo:
	@rm -rf $(PGO_DIR) build/*.o build/*.d conexo
	@mkdir -p $(PGO_DIR)
	$(MAKE) -j4 CXXFLAGS="$(CXXFLAGS) $(PGO_FLAGS) -fprofile-generate=$(PGO_DIR)" LDFLAGS="$(LDFLAGS) $(PGO_FLAGS) -fprofile-generate=$(PGO_DIR)" conexo
	./conexo --cnx6 bench 11 >/dev/null
	./conexo bench 8 >/dev/null
	@rm -f build/*.o build/*.d conexo
	$(MAKE) -j4 CXXFLAGS="$(CXXFLAGS) $(PGO_FLAGS) -fprofile-use=$(PGO_DIR) -Wno-missing-profile" LDFLAGS="$(LDFLAGS) $(PGO_FLAGS) -fprofile-use=$(PGO_DIR)" conexo
	@rm -rf $(PGO_DIR)

test: conexo
	python3 tests/smoke.py
	python3 tests/syzygy_test.py
	python3 tests/perft_test.py ./conexo
clean:
	$(RM) -r build build_tune conexo conexo_tune
