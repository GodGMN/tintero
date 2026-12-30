"""Additional tasks with the same template, greedy policy and no reference leak."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/nemochonk"))
from bench import Tokenizer, chat


def cases():
    yield "Escribe una función Python que agrupe filas por ciudad y sume los importes. Solo código.", 112
    yield "Write TypeScript to parse an array of timestamps and return a sorted list of distinct days. Code only.", 112
    yield "Explica en dos frases por qué vemos la Luna durante el día.", 80
    yield "Explain to a child how soap helps clean greasy dishes, in two short sentences.", 80
    for template, question in [
        ("Registro {i} con valor {x}.", "¿Qué valor tiene el registro 43? Solo el número."),
        ("Row {i} has value {x}.", "What value does row 68 have? Just the number."),
    ]:
        yield "\n".join(template.format(i=i, x=3207 + 37*i) for i in range(90)) + "\n" + question, 48


if __name__ == "__main__":
    tok = Tokenizer.from_gguf(Path(sys.argv[1]))
    for text, cap in cases():
        ids = tok.encode(chat(text), parse_special=True)
        print(len(ids), 0, cap, *ids)
