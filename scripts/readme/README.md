# README artwork

## Update the speed chart

Edit [the results table](../../docs/RESULTS.md). Add a row with the GPU, a short description of the test, the measured decode speed in tokens per second and a link to the measurement. Use single-request figures only. For a new model, copy a whole section and change the heading and rows.

The chart reads the model tables above the horizontal rule (`---`). From the repository root, run the following command with [uv](https://docs.astral.sh/uv/).

```sh
uv run scripts/readme/chart.py
```

The script sorts the rows in each section, adjusts the scale and height and writes [performance.png](../../assets/performance.png). Check in the image and the table together. The chart uses Fontconfig and the P052, Lato and Noto Sans Mono fonts. On Debian or Ubuntu, install them with `sudo apt install fontconfig fonts-urw-base35 fonts-lato fonts-noto-mono`.

## Process a community speed report

Apply the [speed-report label](https://github.com/GodGMN/tintero/issues?q=is%3Aissue%20label%3Aspeed-report) and record a representative measurement in [Community benchmarks](../../docs/RESULTS.md#community-benchmarks). Credit the contributor and link the original issue. Include the prompt length, build, active GPU count and whether the run was cold or warm. Add a chart row for a new GPU and model when the report includes single-request Tintero decode speed.

Thank the contributor and link the published result when closing the report. Track any reproducible bug in a separate issue.

## Record the chat demo

```sh
uv run scripts/readme/demo.py
```

This opens [the web client](../../serve/web/) in headless Chromium and saves [chat.gif](../../assets/chat.gif). It intercepts requests locally and streams a scripted example through the chat renderer. The timing is for readability. No model or GPU is needed.

If Chromium is missing, run `uv run --with playwright playwright install chromium` first.
