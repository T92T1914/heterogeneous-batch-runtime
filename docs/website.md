# Runtime evidence page

The static page explains the retained CPU and CUDA collections without running a
numerical workload or downloading a model. It keeps the original CUDA losses,
CPU wins on small inputs, session setup costs and faster direct CPU inference visible.
Visitors can compare a condition, choose the interval of a complete call or of CUDA events,
and follow the result into its exact raw record, protocol and executed source.

Serve `web/` as the website directory. It has no production JavaScript dependencies,
external fonts, analytics, runtime APIs, model weights or provider binaries. The
full comparison tables, inference outputs and memory observations remain available
without JavaScript. Wide tables scroll within labelled regions that take keyboard focus.

## Data and regeneration

`web/source-pins.json` identifies 24 retained input files. Twenty three come from
source `4f0920dee281924436c4450326caf42d356dd419`. The copied theme token file,
`web/theme-tokens.json`, comes from the theme revision named under Appearance
and accessibility. The
generator rejects changed input bytes before calculating a table.
It derives medians, inclusive quartiles, minima, maxima and first invocations from
the raw CSV/JSON samples. It never imports a native extension, starts inference,
acquires an artifact or calls a benchmark. Historical measurements retain their
executed source identities. Adding a page does not rerun them at a later revision.

```sh
python tools/build_site.py --write
python tools/build_site.py
python -m unittest discover -s tests -p test_site.py -v
node --test tests/site-selection.test.mjs
cd tests/browser
npm ci --ignore-scripts
npx playwright install chromium webkit firefox
npm test
```

`--write` regenerates `web/index.html`, `web/record.html`, `web/evidence.json`,
`web/appearance.css` and `web/favicon.svg`. The command without `--write` checks
their exact bytes.
Both forms then run the provenance check from `tools/render_ownership_figure.py`,
which compares the figure record with its claim input, palette, generator,
pinned font hashes and rendered outputs. After that check, `--write` copies the
four ownership figure renditions, the claim input and the rendering record from
`docs/` into `web/`, and the plain check compares those six copies byte for
byte. Neither form renders the figure. The
[ownership explainer](ownership-explainer.md) gives the separate rendering
commands.

The icon takes its three colors from `docs/figure-tokens-obscur.json`. It shows two
bars that start at one edge, one solid and one outlined, the marks the chart uses in
Obscur for a CPU path and for reused CUDA resources. It is not drawn to a measurement.

Authored prose is in `web/index.template.html`. Both the embedded data and
downloadable JSON contain the same facts. New evidence needs a deliberate input
pin and semantic review, rather than accepting a changed record automatically.

The table above the comparison gives the median complete calls at 1024 by 1024 from
December 26, 2026, after the faster host checks, beside the calls from before them.
Its last row is the reused histogram call of September 29. Each row has its date and
revision, and a test compares the rows with the README's table.

Six collections remain separate in the comparison: initial CPU paths, original CPU/CUDA comparison,
the later CPU stencil dispatch run, histogram reuse, CPU inference and required CUDA
inference. The original native boundary includes result disposal. The histogram
reuse boundary ends with an owned host result and excludes its later destruction.
Inference timings start with prepared tensors and exclude PNG preparation. Device
events are not added to host intervals. ONNX operator placement is not kernel time.

## Appearance and accessibility

The thin CSS adapter uses `clair-obscur-themes/tokens.json` at
`7a57fe750ff50205a17e1d342106a0d3f2777159`. The exact copied token bytes have SHA-256
`889df65e0f4f4eea99a81c535d542e7332b537c000c332402a3ffa6a6cbb15b7`.
Obscur is the default on a first visit and without JavaScript. Auto follows
system appearance. Any selection, Auto included, is applied before paint and
retained under `heterogeneous-batch-runtime.appearance.v1` when storage is
available. Blocked storage leaves a working choice held in memory. Appearance
changes preserve the selected data, timing boundary and linear chart scale.

Inter resolves from local installed faces. Visitors without Inter receive their
system font, with Arial as the final named fallback. The page makes no external
font request and does not distribute font files. A CSS family name alone does not
establish the actual glyph supplier. Browser checks can record resolved fonts
where the engine exposes that evidence. Forced colors, reduced motion, user text
scaling, labels, keyboard focus and the tables that work without JavaScript remain part of review.

The chart gives every path its text label and value shown to five decimal places,
with full stored precision in the JSON and the same linear scale from zero within
a selection. Missing CPU device event intervals read
`Not measured`, not zero. Method identities stay stable when conditions change.
The table carries sample spread rather than presenting the median as a latency
guarantee. Memory tables retain process totals and free bytes on the shared device as
different quantities.

`tests/browser/runtime-page.test.mjs` uses the existing Playwright route with an
owned loopback server, fresh contexts and headless launch only. It performs no
native numerical work and blocks external page requests. Use the existing bounded
project verification controller for execution on a shared PC. Source/static checks,
executed browser checks and a deployed URL journey are separate acceptance steps.
Native foreground checks and checks on a physical display are outside that headless evidence.

The separate manifest and lock for browser checks live in `tests/browser/` and pin Playwright
1.63.0. `RUNTIME_BROWSER_ENGINE` selects `chromium`, `webkit` or `firefox`.
The default is Chromium. `RUNTIME_BROWSER_CHANNEL` may be `chrome` or
`chromium`, with the Chromium engine only. Setting it to another value, or with
another engine, stops the test before a browser starts. The hosted workflow sets `chrome` for its Chromium
job, so that job runs the Google Chrome already installed on the GitHub hosted
runner rather than Playwright's bundled Chromium. Locally, set `chrome` only
when the verification owner has reviewed that installation.
`RUNTIME_SCREENSHOT_DIR` optionally records private actual page captures. No
existing profile is attached and there is no headed fallback. The dependency
installation commands above are setup, not evidence that this machine installed
or executed all three engines.
