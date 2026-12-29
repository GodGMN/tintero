"""Extract the IQ3 lane code for a single-threaded host oracle test."""
from pathlib import Path
import sys

study = Path(__file__).parent
src = study.parents[1]/"src"


def extract(text, start):
    i = text.index(start)
    return text[i:text.index("\n}", i)+2]


def generate():
    expert = (src/"nemochonk/projections.cuh").read_text()
    low = (src/"qwen4/iq_lowbit.cuh").read_text()
    kernel = (study/"reuse.cuh").read_text()
    header = [
        "namespace iq {",
        extract(low, "Q4_INLINE uint32_t signs8("),
        extract(low, "template <bool Permute = false>\n__device__ __forceinline__ int32_t sign_u8x4_i8("),
        "}",
        extract(expert, "template<int Type, bool Permute = false>\n__device__ __forceinline__ void unpack_expert"),
        "namespace reuse {",
        extract(kernel, "template<int Width>\n__device__ __forceinline__ void emit_jobs"),
        extract(kernel, "template<int Type, int Cols, int N, int Unroll>"),
        extract(kernel, "template<int Type, int Cols, int Width, int U>"),
        "}",
    ]
    text = "\n".join(header)
    for symbol in ("__device__", "__forceinline__", "__global__", "Q4_INLINE"):
        text = text.replace(symbol, "")
    return (text.replace("#if defined(__gfx1201__)", "#if 1")
            .replace("__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12", "wmma")
            .replace("__builtin_amdgcn_perm", "permute").replace("__popc", "std::popcount"))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(generate()+"\n")
