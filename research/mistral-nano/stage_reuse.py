"""Generate IQ2 reuse kernels on top of the frozen tiles study."""
import sys
from pathlib import Path

from stage_tiles import stage_iq, patch, follow, add_tiles, once


def stage_reuse(dest, trace64=False):
    stage_iq(dest)
    patch(dest)
    follow(dest)
    add_tiles(dest)
    src, study = dest/"src/nemochonk", dest/"research/mistral-nano"
    kernels = (src/"kernels.cuh").read_text()
    start = kernels.index("__global__ void group_routes(")
    group = kernels[start:kernels.index("\n}", start)+2]
    group = once(group, "void group_routes(const int* ids, int count, int* groups) {",
                 """void group_shared(const int* ids, int count, int* groups, int* hist) {
    constexpr int Tile = 16;""")
    group = once(group, "    starts[e] = first*Tile;", """    if (hist) hist[e] = counts[e];
    emit_jobs<2>(groups+offset(count,2),first,tiles,e);
    emit_jobs<4>(groups+offset(count,4),first,tiles,e);
    starts[e] = first*Tile;""")
    (study/"reuse_schedule.inc").write_text(group+"\n")

    file = src/"engine_profile.hip"
    inc = '#include "research/mistral-nano/tiles_probe.cuh"'
    text = once(file.read_text(), inc, inc+'\n#include "research/mistral-nano/reuse_probe.cuh"')
    launch = "group_routes<Tile><<<1,experts,0,w.mv.stream>>>(w.ids, count, w.indices);"
    text = once(text, launch, """if (Tile==16 && (n==2048 || n==512) &&
            (profile_mask & (reuse::probe_flag|reuse::pair_flag|reuse::quad_flag|reuse::best_flag))) {
            reuse::schedule(w.ids,count,w.indices,b.up_exps.type,b.down_exps.type,w.mv.stream);
        } else """+launch)
    for cols in ("latent", "hidden"):
        text = once(text, f"iq_trial::project<{cols}>", f"reuse::project<{cols}>")
    if trace64:
        # Profile the same device kernels in short bursts. Do not mix
        # the resulting wall times with the separate 8k control runs.
        hook = "            else write(w.streams, b.ffn, w.out, nullptr, n, w.mv.stream);"
        text = once(text, hook, hook+"""
            if (n>=512 && (l%2)==1) {
                iq_trial::ok(hipStreamSynchronize(w.mv.stream));
                const char* sensor = std::getenv("NANO_REUSE_SENSOR");
                if (!sensor) throw std::runtime_error("sensor required");
                for (int wait=0; ; ++wait) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    int temp;
                    if (!(std::ifstream(sensor)>>temp) || temp<1000 || temp>=96000 || wait>=25)
                        throw std::runtime_error("layer cooling");
                    if (temp<=62000) break;
                }
            }""")
    file.write_text(text)

    file = study/"bench_profile.cpp"
    text = once(file.read_text(), "namespace nemo {", """namespace nemo {
namespace reuse {
void begin(const std::string&); void setup(bool); void freeze(); void finish(); void close();
}""")
    text = once(text, "    nemo::profile_mask = mask;", """    nemo::profile_mask = mask;
    nemo::reuse::begin(tag);""")
    text = once(text, "    nemo::profile_mask = 0;", """    nemo::reuse::finish();
    nemo::profile_mask = 0;""")
    a = text.index("    nemo::tiles::setup(replay);")
    b = text.index("    bool ready = replay;", a)
    text = text[:a]+"""    nemo::tiles::setup(true);
    nemo::reuse::setup(replay);
    const std::map<char, int> masks{{'J',501},{'C',1141},{'P',2549},{'Q',4597},{'B',8693}};
"""+text[b:]
    text = once(text, 'order == "P"', 'order == "C"')
    text = once(text, "arm=='P'", "arm=='C'")
    text = once(text, "nemo::tiles::freeze();", "nemo::reuse::freeze();")
    text = once(text, "    nemo::iq_trial::unpin();", """    nemo::reuse::close();
    nemo::iq_trial::unpin();""")
    text = once(text, "using Clock = std::chrono::steady_clock;", """#include "reuse_pace.hpp"
using Clock = std::chrono::steady_clock;""")
    text = once(text, "    nemo::iq_trial::pin();", """    nemo::iq_trial::pin();
    pace.start();""")
    text = once(text, '    roctxRangePushA(("pp_"+tag).c_str());', """    int temp = pace.cool();
    roctxRangePushA(("pp_"+tag).c_str());""")
    text = once(text, "        logits = model.forward(rest.first(n), rest.size() == n);", """
        const auto pause = Clock::now();
        if (pace.sensor && rest.size()!=ids.size()) temp = pace.cool();
        const auto active = Clock::now();
        logits = model.forward(rest.first(n), rest.size() == n);
        if (pace.sensor) {
            sync_device();
            const auto end = Clock::now();
            pace.out << tag << ',' << ids.size()-rest.size() << ',' << n << ',' << temp << ','
                     << std::chrono::duration<double>(active-pause).count() << ','
                     << std::chrono::duration<double>(end-active).count() << std::endl;
            require(bool(pace.out),"failed to record timings");
        }""")
    file.write_text(text)


if __name__ == "__main__":
    stage_reuse(Path(sys.argv[1]), "--trace64" in sys.argv[2:])
