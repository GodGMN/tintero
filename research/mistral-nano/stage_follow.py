"""Apply follow-up probes to a fresh copy. Pin R + W in every arm."""
import sys
from pathlib import Path

from stage_profile import stage_iq, patch, once


def follow(dest):
    folder = dest/"src/nemochonk"
    study = dest/"research/mistral-nano"
    gdp = study/"profile_gdp.cuh"
    # The control ISA multiplies y*b first, then uses three FMAs with
    # x, z, w. In the unrolled C trial the compiler selected x*a first.
    gdp.write_text(once(gdp.read_text(), "w.x*a + w.y*b + w.z*d + w.w*f",
                        "fmaf(w.w, f, fmaf(w.z, d, fmaf(w.x, a, w.y*b)))"))
    src = folder/"engine_profile.hip"
    engine = once(src.read_text(), '#include "research/mistral-nano/profile_gdp.cuh"',
                  '#include "research/mistral-nano/profile_gdp.cuh"\n#include "research/mistral-nano/profile_pack.cuh"')
    launch = "relu_quantize<<<count*hidden/256,256,0,w.mv.stream>>>(w.up, w.mv.q, w.mv.scales);"
    engine = once(engine, launch, """if (Tile == 16 && (profile_mask & 32) && (n==2048 || n==512)) {
            const int tiles = std::min(count, (count+experts*15)/16);
            relu_pack<<<dim3(hidden/32,tiles),128,0,w.mv.stream>>>(
                w.indices, w.up, iq_trial::scratch.packed, iq_trial::scratch.ds);
        } else """ + launch)
    src.write_text(engine)
    p = study/"iq_probe.cuh"
    p.write_text(once(p.read_text(), "        if constexpr (Packed) {", """#ifdef NANO_PROFILE
        if (Packed && !(Cols == hidden && id == 7 && (profile_mask & 32))) {
#else
        if constexpr (Packed) {
#endif"""))
    p = study/"bench_profile.cpp"
    text = once(p.read_text(), "{{'J',0},{'C',1},{'T',2},{'R',4},{'U',8},{'W',16}}",
                "{{'J',20},{'C',21},{'F',52}}")
    text = once(text, "int chosen = 0;", "int chosen = 20;")
    text = once(text, '{"C","TR","UW"}', '{"C","F"}')
    text = once(text, "chosen >= 0 && chosen < 32", "(chosen & 20) == 20 && chosen < 64")
    p.write_text(text)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    stage_iq(path)
    patch(path)
    follow(path)
