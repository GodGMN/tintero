"""Stage a private scan of K16 wave shapes and sparse-index variants."""
import sys
from pathlib import Path

from stage_follow import follow, stage_iq, patch, once


def add_tiles(dest):
    folder, study = dest/"src/nemochonk", dest/"research/mistral-nano"
    proj = folder/"projections.cuh"
    text = proj.read_text()
    decl = "extern int profile_mask;"
    text = once(text, decl, decl + """
namespace tiles {
void dense(const uint8_t*, int, int, const int8_t*, const half*, float*, int,
           const float2*, hipStream_t);
}""")
    text = once(text, """q6_unroll<4><<<dim3((tokens+63)/64,(w.rows+63)/64),dim3(32,4),0,stream>>>(
                                weight_scratch, w.cols, w.rows, q+n, scales+n/32, y, tokens, factors);""",
                """nemo::tiles::dense(weight_scratch, w.cols, w.rows, q+n, scales+n/32, y, tokens, factors, stream);""")
    proj.write_text(text)
    kernels = (folder/"kernels.cuh").read_text()
    # Copy the exact tie break and output compaction from the current kernel.
    a = kernels.index("    const unsigned cutoff = prefix;", kernels.index("__global__ void index_keys_long("))
    b = kernels.index("\n}\n\ninline void select_keys", a)
    (study/"tiles_compact.inc").write_text(kernels[a:b]+"\n")
    src = folder/"engine_profile.hip"
    inc = '#include "research/mistral-nano/iq_probe.cuh"'
    engine = once(src.read_text(), inc, inc+'\n#include "research/mistral-nano/tiles_probe.cuh"')
    point = "                if (w.mv.fast_decode && count >= index_query_tile) {"
    engine = once(engine, point, """                if ((profile_mask & (512|256|128)) && w.mv.fast_decode && !verify && !start &&
                    (n == 512 || n == 2048) && pos >= index_limit && visible <= 65536 && count >= index_query_tile) {
                    tiles::sparse(q, weights, s.kv, w.scores, indices, pos+first, visible, count, n, w.mv.stream);
                    continue;
                }
""" + point)
    src.write_text(engine)
    bench = study/"bench_profile.cpp"
    text = bench.read_text()
    text = once(text, "namespace nemo {", """namespace nemo {
namespace tiles { void setup(bool); void freeze(); void test_ties(); }""")
    a = text.index("    std::map<char, int> masks")
    b = text.index("    std::cout << std::setprecision", a)
    text = text[:a] + """    const bool replay = argc == 3;
    if (replay) require(std::string_view(argv[2])=="--replay","expected --replay");
    nemo::tiles::setup(replay);
    if (!replay) nemo::tiles::test_ties();
    const std::map<char, int> masks{{'J',53},{'K',117},{'I',437},{'B',501},{'P',565}};
    bool ready = replay;
""" + text[b:]
    text = once(text, "order.front() == 'J'", "(ready ? order.front() == 'J' : order == \"P\")")
    a = text.index("        if (order.find('B')")
    b = text.index("        Result ref;", a)
    text = text[:a]+text[b:]
    a = text.index("            if (!match)")
    b = text.index("            std::cout << name", a)
    text = text[:a]+"""            if (arm=='P') {
                nemo::tiles::freeze();
                ready = true;
            }
""" + text[b:]
    text = once(text, "match || (arm != 'J' && arm != 'B')", "match")
    bench.write_text(text)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    stage_iq(path)
    patch(path)
    follow(path)
    add_tiles(path)
