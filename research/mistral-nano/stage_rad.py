"""Generate private HIP translation units for the Radiance experiments."""
import sys
from pathlib import Path

from stage import stage


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Recheck patch point: {before}")
    return source.replace(before, after)


def prepare(dest):
    stage(dest)
    folder = dest / "src/nemochonk"
    header = folder / "projections.cuh"
    text = header.read_text()
    # Generate the fused pair from the original primitives, changing only
    # the source of each row and the destination of the result.
    pack = text[text.index("__global__ void pack_q6_weights"):text.index(
        "#if defined(__gfx1201__)", text.index("__global__ void pack_q6_weights"))]
    pack = once(pack, "pack_q6_weights(const uint8_t* w,", "pack_four(Four<const uint8_t> in,")
    pack = once(pack, "const uint8_t* p = w + size_t(row)*stride",
                "int r = row; const int j = projection(r);\n"
                "    const uint8_t* p = in.ptr[j] + size_t(r)*stride")
    project = text[text.index("template<bool Packed>\n__global__ void project_q6_wmma"):
                   text.index("// Reuse each activation across adjacent rows")]
    project = once(project, "project_q6_wmma(", "project_four(")
    project = once(project, "float* __restrict__ y,", "Four<float> out,")
    project = once(project, "y[token*rows + row] =", """{
        int r = row;
        const int j = projection(r);
        const int pitch = j == 0 ? 3072 : j == 1 ? 9216 : j == 2 ? 4608 : 1536;
        out.ptr[j][token*pitch + r] =""")
    project = once(project, " + (dot[1]+dot[3]);", " + (dot[1]+dot[3]);\n    }")
    (folder / "quad.cuh").write_text("""
namespace nemo {
template<class T> struct Four { T* ptr[4]; };
__device__ __forceinline__ int projection(int& r) {
    if (r < 3072) return 0;
    r -= 3072;
    if (r < 9216) return 1;
    r -= 9216;
    if (r < 4608) return 2;
    r -= 4608;
    return 3;
}
""" + pack + project + """
inline void quad(Workspace& w, const Layer& b, int n) {
    constexpr int rows = 18432;
    const size_t count = size_t(rows)*width;
    const int tiles = (n+15)/16;
    const int bytes = n*width;
    auto& mv = w.mv;
    if (count + count/32*sizeof(float2) > mv.weight_capacity ||
        bytes + size_t(tiles)*16*width > mv.q_capacity)
        throw std::runtime_error("quad scratch too small");
    for (auto* tensor : {&b.q, &b.k, &b.v, &b.gate})
        if (tensor->type != 14 || tensor->stride != size_t(tensor->rows)*(width/256*210))
            throw std::runtime_error("quad requires packed Q6_K");
    auto* f = reinterpret_cast<float2*>(mv.weight_scratch + count);
    pack_q6_input<<<dim3(width/256,tiles),dim3(32,16),0,mv.stream>>>(
        mv.q, mv.scales, mv.q+bytes, mv.scales+bytes/32, width, n);
    pack_four<<<dim3(width/256,rows/16),dim3(32,8),0,mv.stream>>>(
        Four<const uint8_t>{{b.q.data,b.k.data,b.v.data,b.gate.data}}, width/256*210,
        reinterpret_cast<uint4*>(mv.weight_scratch), f);
    project_four<true><<<dim3((tiles+1)/2,rows/16,2),dim3(32,8),0,mv.stream>>>(
        mv.weight_scratch, width, rows, 0, mv.q+bytes, mv.scales+bytes/32,
        Four<float>{{w.q,w.k,w.v,w.gate}}, n, f);
}
}
""")
    # Keep K16 opt-in and use only already-packed, multi-row prefill calls.
    launch = "project_q6_wmma<true><<<grid,dim3(32,8),0,stream>>>("
    text = once(text, launch, """
#ifdef NANO_RAD_AB
                        if (study_k16)
                            q6_k16<<<dim3((tokens+63)/64,(w.rows+63)/64),dim3(32,4),0,stream>>>(
                                weight_scratch, w.cols, w.rows, q+n, scales+n/32, y, tokens, factors);
                        else
#endif
                        """ + launch)
    text = text.replace("namespace nemo {", """namespace nemo {
#ifdef NANO_RAD_AB
extern bool study_k16, study_quad;
__global__ void q6_k16(const uint8_t*, int, int, const int8_t*, const half*, float*, int, const float2*);
#endif""", 1)
    header.write_text(text + """
#ifdef NANO_RAD_AB
#include "research/mistral-nano/q6_k16.hip"
#endif
""")
    engine = (folder / "engine_chunk.hip").read_text()
    # Workspace is in nemo's anonymous namespace. The helper is included
    # after that namespace has closed, before the engine implementation.
    engine = once(engine, "struct Engine::Impl {", """} // namespace nemo
#include "quad.cuh"
namespace nemo {
struct Engine::Impl {""")
    engine = once(engine, """                input(b.q, w.q);
                input(b.k, w.k);
                input(b.v, w.v);
                if (b.recurrent()) {
                    input(b.gate, w.gate);""", """                const bool fused = study_quad && b.recurrent() && n >= 384;
                if (fused) quad(w, b, n);
                else {
                    input(b.q, w.q);
                    input(b.k, w.k);
                    input(b.v, w.v);
                }
                if (b.recurrent()) {
                    if (!fused) input(b.gate, w.gate);""")
    (folder / "engine_rad.hip").write_text(engine)
    with (dest / "CMakeLists.txt").open("a") as out:
        out.write("""
add_executable(bench_k16 EXCLUDE_FROM_ALL research/mistral-nano/bench_q6.hip src/nemochonk/model.cpp)
target_compile_definitions(bench_k16 PRIVATE STUDY_K16=1)
target_include_directories(bench_k16 PRIVATE .)
target_link_libraries(bench_k16 PRIVATE ik2_kernels)
add_executable(bench_rad EXCLUDE_FROM_ALL research/mistral-nano/bench_rad.cpp
               src/nemochonk/engine_rad.hip src/nemochonk/model.cpp)
target_compile_definitions(bench_rad PRIVATE NANO_RAD_AB=1)
target_include_directories(bench_rad PRIVATE src .)
target_link_libraries(bench_rad PRIVATE ik2_kernels)
""")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
