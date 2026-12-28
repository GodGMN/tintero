"""Exercise a running NemoChonk Tintero service on loopback. No external tools are executed."""
import argparse
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8085)
    args = parser.parse_args()

    def post(path, **body):
        data = dict(model="nemochonk-nano", temperature=0, **body)
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/{path}", json.dumps(data).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as response:
            if body.get("stream"):
                return response.read().decode()
            return json.load(response)

    def chat(text, **kwargs):
        messages = [{"role": "user", "content": text}]
        result = post("chat/completions", messages=messages, max_tokens=256, **kwargs)
        return result["choices"][0]["message"]

    def check(predicate, result):
        if not predicate:
            raise RuntimeError(result)
        print(result, flush=True)

    msg = chat("¿Cuánto es 37 multiplicado por 19? Responde únicamente con el número entero.")
    check(msg["content"].strip() == "703", msg["content"])
    msg = chat("Devuelve solo un objeto JSON sin markdown con las claves ciudad y pais para la capital de Portugal. "
               "Usa los nombres en español.")
    check(json.loads(msg["content"]) == {"ciudad": "Lisboa", "pais": "Portugal"}, msg["content"])
    fn = {"type": "function", "function": {"name": "weather", "description": "Get weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    question = "What is the weather in Paris?"
    msg = chat(question, tools=[fn], tool_choice={"type": "function", "function": {"name": "weather"}})
    call, = msg["tool_calls"]
    check(call["function"]["name"] == "weather" and json.loads(call["function"]["arguments"]) == {"city": "Paris"},
          call["function"])
    messages = [{"role": "user", "content": question}, msg,
                {"role": "tool", "tool_call_id": call["id"], "content": "Sunny. Temperature 23 degrees Celsius."}]
    msg = post("chat/completions", messages=messages, tools=[fn], max_tokens=256)["choices"][0]["message"]
    check("23" in (msg.get("content") or ""), msg.get("content"))
    obj = post("responses", input="Give the capital of Italy in one word.", max_output_tokens=128, store=False)
    text = "".join(part["text"] for item in obj["output"] if item["type"] == "message" for part in item["content"])
    check("Rome" in text, text)
    obj = post("messages", messages=[{"role": "user", "content": "What is 2 + 5? Only answer with the number."}],
               max_tokens=192)
    text = "".join(part["text"] for part in obj["content"] if part["type"] == "text")
    check(text.strip() == "7", text)
    stream = post("chat/completions", messages=[{"role": "user", "content": "What color is grass? One word."}],
                  stream=True, max_tokens=192)
    chunks = [line[6:] for line in stream.splitlines() if line.startswith("data: ")]
    text = "".join(choice["delta"].get("content") or "" for raw in chunks[:-1]
                   for choice in json.loads(raw)["choices"])
    check(chunks[-1] == "[DONE]" and "green" in text.lower(), text)
    code = "Write just a Python function named stable_unique(xs) that returns unique integers preserving first occurrence, in linear time. Include no tests."
    choice = post("chat/completions", messages=[{"role": "user", "content": code}], max_tokens=512)["choices"][0]
    text = choice["message"].get("content") or ""
    check(choice["finish_reason"] == "stop" and "def stable_unique(" in text and "return " in text, text)


if __name__ == "__main__":
    main()
