# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright", "pillow>=10"]
# ///
"""Record the actual web client with a scripted SSE reply. No model or server needed."""

from io import BytesIO
from pathlib import Path
from shutil import which
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "serve/web"
PROMPT = "Draw a pixel heart in Python and show the output."
CODE = '''for n in [54, 127, 127, 62, 28, 8]:
    print("".join("██" if b == "1" else "  " for b in f"{n:07b}"))'''
HEART = "  ████  ████  \n██████████████\n██████████████\n  ██████████  \n    ██████    \n      ██      "


def respond(route):
    path = urlsplit(route.request.url).path
    if path == "/":
        route.fulfill(path=WEB / "index.html")
    elif path.startswith("/web/"):
        route.fulfill(path=WEB / Path(path).name)
    elif path == "/health":
        route.fulfill(json={"ready": True, "status": "ok", "model": "Qwen4-35B-A3B",
                            "max_context": 131072, "version": (ROOT / "VERSION").read_text().strip()})
    else:
        route.fulfill(json={})


def record(page):
    frames, durations = [], []

    def frame(ms):
        page.evaluate("() => new Promise(requestAnimationFrame)")
        png = page.screenshot(animations="disabled", caret="hide")
        frames.append(Image.open(BytesIO(png)).convert("RGB"))
        durations.append(ms)

    page.route("**/*", respond)
    page.add_init_script("""
        const get = window.fetch;
        let writing = false;
        window.fetch = (url, opts) => {
            if (url === "metrics" && writing)
                return Response.json({live: {state: "generating"}});
            if (url !== "v1/chat/completions") return get(url, opts);
            writing = true;
            return new Response(new ReadableStream({start(controller) {
                window.writeChunk = content => {
                    const data = JSON.stringify({choices: [{delta: {content}}]});
                    controller.enqueue(new TextEncoder().encode("data: " + data + "\\n\\n"));
                };
                window.finishReply = () => { writing = false; controller.close(); };
            }}));
        };
    """)
    page.goto("https://tintero.invalid/#chat")
    page.locator('[data-s="idle"]').wait_for()
    page.get_by_text("New chat").click()
    page.get_by_label("Thinking").select_option("none")
    field = page.get_by_label("Message", exact=True)
    field.focus()
    # Replay timing is unrelated to inference speed.
    page.add_style_tag(content=".msg .stats {display:none}")
    page.evaluate("""async () => {
        const {S, emit} = await import("/web/lib.js");
        window.showState = state => { S.metrics = {live: {state}}; emit(); };
        const pointer = document.createElement("div");
        pointer.style = "position:fixed;z-index:100;pointer-events:none;filter:drop-shadow(0 1px 2px #0004)";
        pointer.innerHTML = '<svg width="23" height="28"><path d="M2 2L3 23L9 17L14 26L18 24L13 15L21 15Z" fill="#041927" stroke="white" stroke-width="1.5"/></svg>';
        document.body.append(pointer);
        window.moveToPoint = (x, y) => { pointer.style.left = x + "px"; pointer.style.top = y + "px"; };
        moveToPoint(-50, -50);
    }""")

    def point(start, target):
        box = target.bounding_box()
        end = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        for i in range(1, 13):
            t = 1 - (1 - i / 12) ** 3
            x, y = [a + (b - a) * t for a, b in zip(start, end)]
            page.mouse.move(x, y)
            page.evaluate("([x, y]) => moveToPoint(x, y)", [x, y])
            frame(40)
        return end

    frame(850)
    for end in range(2, len(PROMPT) + 2, 2):
        field.fill(PROMPT[:end])
        frame(80)
    durations[-1] = 550
    send = page.get_by_role("button", name="Send")
    pos = point((995, 680), send)
    send.click()
    page.evaluate("showState('generating')")
    page.wait_for_function("typeof writeChunk === 'function'")
    frame(240)
    chunks = ["```python\n"] + [CODE[i:i+4] for i in range(0, len(CODE), 4)]
    chunks += ["\n```\n\n```text\n", *[row + "\n" for row in HEART.splitlines()], "```"]
    for chunk in chunks:
        page.evaluate("s => writeChunk(s)", chunk)
        frame(130 if "█" in chunk else 80)
    page.evaluate("finishReply(); showState('idle')")
    page.get_by_role("button", name="Retry").wait_for()
    assert page.locator("pre").all_text_contents() == [CODE, HEART]
    frame(900)
    copy = page.locator(".code-head button").first
    point(pos, copy)
    copy.click()
    page.get_by_text("Copied", exact=True).wait_for()
    frame(1250)
    page.evaluate("moveToPoint(-50, -50)")
    page.mouse.move(0, 0)
    page.get_by_text("Copied", exact=True).wait_for(state="hidden")
    frame(1550)
    frames[0].save(ROOT / "assets/chat.gif", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True, disposal=1)


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=which("chromium"))
        record(browser.new_page(viewport={"width": 1000, "height": 700},
                                device_scale_factor=1.25, color_scheme="light"))
        browser.close()
