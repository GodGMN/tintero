"""Reproduce the combined IQ7 and K16 trial plus isolated follow-up probes."""
import sys
from pathlib import Path

from stage_iq import stage_iq
from stage_rad import once


def patch(dest):
    folder = dest / "src/nemochonk"
    study = dest / "research/mistral-nano"
    proj = folder / "projections.cuh"
    text = proj.read_text()
    decl = "__global__ void q6_k16(const uint8_t*, int, int, const int8_t*, const half*, float*, int, const float2*);"
    text = once(text, decl, decl + "\nextern int profile_mask;\n" +
                "template<int Unroll> " + decl.replace("q6_k16", "q6_unroll"))
    launch = """q6_k16<<<dim3((tokens+63)/64,(w.rows+63)/64),dim3(32,4),0,stream>>>(
                                weight_scratch, w.cols, w.rows, q+n, scales+n/32, y, tokens, factors);"""
    text = once(text, launch, """{
#ifdef NANO_PROFILE
                            if (profile_mask & 8)
                                """ + launch.replace("q6_k16", "q6_unroll<2>") + """
                            else if (profile_mask & 16)
                                """ + launch.replace("q6_k16", "q6_unroll<4>") + """
                            else
#endif
                                """ + launch + """
                        }""")
    # Keep K16 arithmetic in order. Change only the inner 8-iteration loop.
    kernel = (study/"q6_k16.hip").read_text()
    kernel = once(kernel, "__global__ void q6_k16(", "template<int Unroll>\n__global__ void q6_unroll(")
    kernel = once(kernel, "#pragma unroll 1\n        for (int s", "#pragma unroll Unroll\n        for (int s")
    proj.write_text(text + "\n#ifdef NANO_PROFILE\n" + kernel + "\n#endif\n")
    engine = (folder/"engine_iq.hip").read_text()
    engine = once(engine, '#include "quad.cuh"', """#include "quad.cuh"
#include "research/mistral-nano/profile_gdp.cuh" """.rstrip())
    conv = "for (int i = 0; i < (verify ? n : 1); ++i) {"
    engine = once(engine, conv, """if ((profile_mask & 1) && !verify && n >= 16 && n%16 == 0) {
                conv_parallel<<<dim3(channels/256,n/16),256,0,w.mv.stream>>>(
                    s.history, w.q, w.k, w.v, b.conv.f32(), w.mixed, n);
            } else """ + conv)
    rec = "recurrent<<<dim3(heads,16), dim3(32,4), 0, w.mv.stream>>>"
    engine = once(engine, rec, """if ((profile_mask & 6) && !verify && n >= 16 && n%2 == 0) {
            auto launch = [&]<bool Precomputed>() {
                if constexpr (Precomputed)
                    gates_once<<<n,heads,0,w.mv.stream>>>(w.alpha, w.beta, b.dt.f32(), b.decay.f32());
                recurrent_pp<Precomputed><<<dim3(heads,16),dim3(32,4),0,w.mv.stream>>>(
                    s.recurrent, w.mixed, w.alpha, w.beta, b.dt.f32(), b.decay.f32(), w.gate, w.out, n);
            };
            if (profile_mask & 4) launch.template operator()<true>();
            else launch.template operator()<false>();
        } else """ + rec)
    # Pin the previous study's selection instead of timing it inside rocprof.
    engine += """
namespace nemo::iq_trial {
void pin() {
    constexpr size_t bytes = (2048*selected+experts*15)*hidden;
    ok(hipMalloc(&scratch.packed, bytes));
    ok(hipMalloc(&scratch.ds, bytes/32*sizeof(half)));
    for (auto& batch : scores) for (auto& dir : batch) for (auto& s : dir) s.fast = 7;
}
void unpin() {
    ok(hipFree(scratch.packed));
    ok(hipFree(scratch.ds));
}
}
"""
    (folder/"engine_profile.hip").write_text(engine)
    with (dest/"CMakeLists.txt").open("a") as out:
        out.write("""
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_library(PROFILE_ROCTX rocprofiler-sdk-roctx REQUIRED)
add_executable(bench_profile EXCLUDE_FROM_ALL research/mistral-nano/bench_profile.cpp
               src/nemochonk/engine_profile.hip src/nemochonk/model.cpp)
target_compile_definitions(bench_profile PRIVATE NANO_RAD_AB=1 NANO_PROFILE=1)
target_include_directories(bench_profile PRIVATE src .)
target_link_libraries(bench_profile PRIVATE ik2_kernels OpenSSL::Crypto ${PROFILE_ROCTX})
""")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    stage_iq(path)
    patch(path)
