# Own the work until it returns

A job sums `[2, -3, 5]` under the mask `[1, 0, 1]`. It waits in the queue of the
[runtime](../src/runtime.cpp) with the arrays it captured. A worker marks it `running`,
adds the selected `2` and `5` to get `7.0` and destroys the captured arrays. Only then
does the job read `completed`.

A job cancelled while it waits never starts. One cancelled while it runs records the
request and still ends as `completed`. The test in
[`tests/native.cpp`](../tests/native.cpp) checks both. The synchronous native
API borrows its input until it returns, and Python copies its input before releasing
the GIL, as the [contracts](contracts.md) and [binding](../src/bindings.cpp) state.

The README's diagram is conceptual. It is not a native run, a timing observation or a
CPU/GPU comparison, and it does not promise that a cancelled request publishes
the illustrated result. The numerical and performance records retain their own
source and hardware conditions.

The Obscur [wide](runtime-ownership-obscur.png) and
[narrow](runtime-ownership-obscur-narrow.png) renditions carry the same example.
[Editable generator](../tools/render_ownership_figure.py),
[claim inputs](runtime-ownership-input.json) and
[rendering record](runtime-ownership-figure.json) retain the source and font
identities. SVG editions preserve labels as outlines. No fonts are distributed.
The colors come from the monochrome Obscur tokens in
[figure-tokens-obscur.json](figure-tokens-obscur.json), copied from a pinned
revision of the theme project, so the figure has no hue. The cancellation rule
stands apart by its Bold weight and its place at the head of the footer. The page keeps its own appearance
tokens in `web/theme-tokens.json`.

To regenerate in an isolated environment with the plotting dependencies and
genuine static Inter Regular, SemiBold and Bold files:

```sh
python -m pip install -r requirements-figures.txt
python tools/render_ownership_figure.py --font-dir "$INTER_FONT_DIR"
python tools/render_ownership_figure.py --check
python tools/build_site.py --write
```

The public page opens in Obscur and remains Obscur without JavaScript. Explicit
Clair and Auto choices remain available. Auto follows the system appearance and
is now saved explicitly. Older versions stored Auto by removing the preference,
so an old Auto selection and a first visit cannot be distinguished. Both receive
the new default until the visitor selects a preference. Saved Clair and Obscur
choices remain effective. Blocked storage still permits switching within the page.
