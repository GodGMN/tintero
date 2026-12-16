# README artwork

## Update the speed chart

Edit [the results table](../../docs/RESULTS.md). Add a row with the GPU, a short description of the test, the measured decode speed in tokens per second and a link to the measurement. Use single-request figures only. For a new model, copy a whole section and change the heading and rows.

From the repository root, run the following command with [uv](https://docs.astral.sh/uv/).

```sh
uv run scripts/readme/chart.py
```

The script sorts the rows in each section, adjusts the scale and height and writes [performance.png](../../assets/performance.png). Check in the image and the table together. The chart uses Fontconfig and the P052, Lato and Noto Sans Mono fonts. On Debian or Ubuntu, install them with `sudo apt install fontconfig fonts-urw-base35 fonts-lato fonts-noto-mono`.

## Record the chat demo

```sh
uv run scripts/readme/demo.py
```

This opens [the web client](../../serve/web/) in headless Chromium and saves [chat.gif](../../assets/chat.gif). It intercepts requests locally and streams a scripted example through the chat renderer. The timing is for readability. No model or GPU is needed.

If Chromium is missing, run `uv run --with playwright playwright install chromium` first.
