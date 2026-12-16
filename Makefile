CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
SRC := $(wildcard src/*.cpp)
OBJ := $(patsubst src/%.cpp,build/%.o,$(SRC))
TUNE_OBJ := $(patsubst src/%.cpp,build_tune/%.o,$(SRC))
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

build_tune/%.o: src/%.cpp
	@mkdir -p build_tune
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DTUNE_PARAMS -flto=auto -pthread -MMD -MP -c $< -o $@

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
	python3 tests/perft_test.py ./conexo
clean:
	$(RM) -r build build_tune conexo conexo_tune
