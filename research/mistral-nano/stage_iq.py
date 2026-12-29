"""Build the IQ study on a private copy of the Radiance controls."""
import sys
from pathlib import Path

from stage_rad import once, prepare


def stage_iq(dest):
    prepare(dest)
    folder = dest / "src/nemochonk"
    engine = (folder / "engine_rad.hip").read_text()
    engine = once(engine, '#include "quad.cuh"',
                  '#include "quad.cuh"\n#include "research/mistral-nano/iq_probe.cuh"')
    for cols, name, offset in [("latent", "up", ""), ("hidden", "down", "+count")]:
        args = f"(b.{name}_exps.type, w.{name}, count, w.pointers{offset}, w.indices);"
        launch = f"w.mv.project_routes<Tile, {cols}>" + args
        engine = once(engine, launch,
                      f"if constexpr (Tile == 16) iq_trial::project<{cols}>(w.mv, {args[1:]}\n"
                      f"        else {launch}")
    (folder / "engine_iq.hip").write_text(engine)
    with (dest / "CMakeLists.txt").open("a") as out:
        out.write("""
add_executable(bench_iq EXCLUDE_FROM_ALL research/mistral-nano/bench_rad.cpp
               src/nemochonk/engine_iq.hip src/nemochonk/model.cpp)
target_compile_definitions(bench_iq PRIVATE NANO_RAD_AB=1 NANO_IQ_AB=1)
target_include_directories(bench_iq PRIVATE src .)
target_link_libraries(bench_iq PRIVATE ik2_kernels)
""")


if __name__ == "__main__":
    stage_iq(Path(sys.argv[1]))
