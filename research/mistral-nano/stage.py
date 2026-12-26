"""Stage the isolated gfx1201 A/B in a NEW directory. Never patch the checkout."""
import shutil
import sys
from pathlib import Path


def stage(dest):
    root = Path(__file__).resolve().parents[2]
    dest.mkdir()
    for folder in ("src", "tests", "third_party", "include", "cmake", "tools", "research/mistral-nano"):
        shutil.copytree(root / folder, dest / folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(root / "VERSION", dest / "VERSION")
    source = dest / "src/nemochonk/projections.cuh"
    text = source.read_text()
    launch = "project_q6_wmma<true><<<grid,dim3(32,8),0,stream>>>("
    if text.count(launch) != 1:
        raise ValueError("Check Q6 dispatch before updating this experiment")
    # Keep all other targets unchanged, including the independent microbenchmark.
    patch = """
#ifdef NANO_Q6_AB
                        extern bool paired_experiment;
                        if (paired_experiment)
                            q6_paired<<<grid,dim3(32,4),0,stream>>>(
                                weight_scratch, w.cols, w.rows, 0, q+n, scales+n/32, y, tokens, factors);
                        else
#endif
                        """
    text = text.replace(launch, patch + launch)
    text = text.replace("namespace nemo {", """namespace nemo {
#ifdef NANO_Q6_AB
__global__ void q6_paired(const uint8_t*, int, int, int, const int8_t*, const half*, float*, int, const float2*);
#endif""", 1)
    source.write_text(text + """
#ifdef NANO_Q6_AB
#include "research/mistral-nano/q6_waves.hip"
#endif
""")
    # Change only the constructor guard, in a separate translation unit.
    engine = dest / "src/nemochonk/engine_hip.cu"
    guard = "batch < 1 || batch > 512"
    original = engine.read_text()
    if original.count(guard) != 1:
        raise ValueError("Check batch validation before staging the chunk trial")
    engine.with_name("engine_chunk.hip").write_text(original.replace(guard, "batch < 1 || batch > 4096"))
    (dest / "CMakeLists.txt").write_text((root / "CMakeLists.txt").read_text() + """
add_executable(bench_q6 research/mistral-nano/bench_q6.hip src/nemochonk/model.cpp)
target_include_directories(bench_q6 PRIVATE .)
target_link_libraries(bench_q6 PRIVATE ik2_kernels)
add_executable(bench_suffix research/mistral-nano/bench_suffix.cpp src/nemochonk/engine_hip.cu src/nemochonk/model.cpp)
target_compile_definitions(bench_suffix PRIVATE NANO_Q6_AB=1)
target_include_directories(bench_suffix PRIVATE src .)
target_link_libraries(bench_suffix PRIVATE ik2_kernels)
add_executable(bench_chunk EXCLUDE_FROM_ALL research/mistral-nano/bench_chunk.cpp
               src/nemochonk/engine_chunk.hip src/nemochonk/model.cpp)
target_include_directories(bench_chunk PRIVATE src .)
target_link_libraries(bench_chunk PRIVATE ik2_kernels)
""")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
