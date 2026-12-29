"""Build the IQ3_XXS follow-up on the paced IQ2 experiment, in a new tree."""
import sys
from pathlib import Path

from stage_reuse import once, stage_reuse


def stage_iq3(dest):
    stage_reuse(dest, trace64=True)
    file = dest/"src/nemochonk/engine_profile.hip"
    inc = '#include "research/mistral-nano/reuse_probe.cuh"'
    text = once(file.read_text(), inc, """#define NANO_REUSE_IQ3
namespace nemo::reuse { double cooling = 0; }
"""+inc)
    # Start the pause clock AFTER waiting for the engine stream. Neither
    # device work nor host synchronization counts as a cooling break.
    line = '                const char* sensor = std::getenv("NANO_REUSE_SENSOR");'
    text = once(text, line, "                const auto pause = std::chrono::steady_clock::now();\n"+line)
    text = once(text, "                    if (temp<=62000) break;\n                }",
                """                    if (temp<=62000) break;
                }
                reuse::cooling += std::chrono::duration<double>(
                    std::chrono::steady_clock::now()-pause).count();""")
    file.write_text(text)

    study = dest/"research/mistral-nano"
    file = study/"reuse_pace.hpp"
    file.write_text(once(file.read_text(), "rest_s,active_s", "rest_s,forward_s,cooling_s"))
    file = study/"bench_profile.cpp"
    text = once(file.read_text(), "namespace reuse {", "namespace reuse {\nextern double cooling;")
    text = once(text, "        const auto active = Clock::now();",
                "        nemo::reuse::cooling = 0;\n        const auto active = Clock::now();")
    text = once(text, "(end-active).count() << std::endl;",
                "(end-active).count() << ',' << nemo::reuse::cooling << std::endl;")
    text = once(text, "{{'J',501},{'C',1141},{'P',2549},{'Q',4597},{'B',8693}}",
                "{{'J',8693},{'C',1141},{'B',25077}}")
    text = once(text, "ready ? order.front() == 'J'", 'ready ? order.find_first_not_of("JB") == std::string::npos')
    # Greedy decode is only a correctness check. Bound its thermal bursts too.
    text = once(text, "    while (int(r.ids.size()) < limit && r.ids.back() != 2)\n"
                "        r.ids.push_back(model.decode_greedy(r.ids.back()));",
                """    while (int(r.ids.size()) < limit && r.ids.back() != 2) {
        if (r.ids.size()%32 == 1) pace.cool();
        r.ids.push_back(model.decode_greedy(r.ids.back()));
    }""")
    file.write_text(text)


if __name__ == "__main__":
    stage_iq3(Path(sys.argv[1]))
