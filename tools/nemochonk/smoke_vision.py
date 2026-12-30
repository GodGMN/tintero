"""Check Pixtral OCR, image order and conversation state on a running Nano server."""
import argparse
import base64
import io
import json
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def card(code, background):
    image = Image.new("RGB", (448, 168), background)
    draw = ImageDraw.Draw(image)
    draw.text((224, 84), code, fill="white", anchor="mm", font=ImageFont.truetype("DejaVuSans-Bold.ttf", 88))
    return image


def dashboard():
    image = Image.new("RGB", (896, 504), "#f0f3f6")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 896, 72), fill="#102640")
    draw.text((32, 18), "Warehouse  /  Orders", font=ImageFont.truetype("DejaVuSans-Bold.ttf", 28), fill="white")
    for row, fields in enumerate([("Order", "Destination", "Status"), ("17392", "Lisbon", "Shipped"),
                                  ("62854", "Madrid", "Pending"), ("35628", "Rome", "Shipped")]):
        y = 116 + 82 * row
        draw.rectangle((32, y, 864, y+80), fill="white" if row else "#dae4f0")
        for x, label in zip((56, 315, 640), fields):
            draw.text((x, y+19), label, font=ImageFont.truetype("DejaVuSans.ttf", 30), fill="#102640")
    return image


def user(text, *pictures):
    content = []
    for image in pictures:
        data = io.BytesIO()
        image.save(data, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8085)
    args = parser.parse_args()

    def check(messages, expected):
        data = dict(model="nemochonk-nano", messages=messages, temperature=0, max_tokens=128)
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                     json.dumps(data).encode(), {"Content-Type": "application/json"})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as response:
            result = json.load(response)
        answer = result["choices"][0]["message"]["content"].strip()
        print(json.dumps(dict(expected=expected, answer=answer, usage=result.get("usage"),
                              seconds=round(time.monotonic()-start, 3))), flush=True)
        if answer != expected:
            raise RuntimeError(f"expected {expected!r}, received {answer!r}")
        return {"role": "assistant", "content": answer}

    a, b = card("K7P42", "#104aca"), card("R8X36", "#145738")
    prompt = "Read the code. Reply with the code only."
    first = user(prompt, a)
    reply = check([first], "K7P42")
    check([user(prompt, b)], "R8X36")
    check([first, reply, user("What color is the background? Reply with one lowercase English word.")], "blue")
    check([user("Read both codes from left to right. Separate them with one space. No other text.", b, a)],
          "R8X36 K7P42")
    check([user("Which order is pending? Reply with its number only.", dashboard())], "62854")
    check([user("What is 37 times 19? Answer with the number only.")], "703")


if __name__ == "__main__":
    main()
