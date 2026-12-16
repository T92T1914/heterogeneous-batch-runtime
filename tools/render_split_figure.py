"""Render the steps of the split probe session as an Obscur chart.

The values come from tools/report_cuda_split.py, which checks every input against its receipt.
Generation requires --font-dir or HBR_FONT_DIR with the pinned static Inter faces.
--check recomputes the values and reads the committed exports without loading plotting
libraries. No workload, native package or device is executed by this renderer.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cost_model  # noqa: E402
import report_cuda_split  # noqa: E402

_spec = importlib.util.spec_from_file_location("render_ownership_figure", ROOT / "tools" / "render_ownership_figure.py")
ownership = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ownership)

RECORD = report_cuda_split.FIGURE_RECORD
NAME = report_cuda_split.FIGURE
FILES = tuple(f"docs/{NAME}{suffix}" for suffix in (".png", ".svg", "-narrow.png", "-narrow.svg"))
SOURCES = ("docs/evidence/cuda-split-calls.csv", "docs/evidence/cuda-split-steps.csv",
           "docs/evidence/cuda-split-execution.json", "docs/evidence/cuda-split-forecast.json")
INPUTS = (ownership.PALETTE, "tools/render_split_figure.py", "tools/render_ownership_figure.py")
# Sources hashed as text with LF line ends, as the repository keeps them, so a copy with CRLF line
# ends reads the same.
TEXT_SOURCES = ("docs/evidence/cuda-split-execution.json",)
SIDE = 32
PT = ownership.PT
EDITIONS = {
    False: {"name": NAME, "width": 1800, "margin": 72, "columns": 2, "panel_gap": 78,
            "sizes_pt": {"title": 40, "subtitle": 30, "panel_title": 32, "body": 30, "footer": 30}},
    True: {"name": NAME + "-narrow", "width": 960, "margin": 48, "columns": 1, "panel_gap": 56,
           "sizes_pt": {"title": 40, "subtitle": 33, "panel_title": 34, "body": 33, "footer": 33}},
}
SPACING = {"title_to_subtitle": 16, "before_panels": 48, "title_to_rows": 20, "label_to_bar": 8, "bar": 30,
           "bar_gap": 22, "row_gap": 30, "value_gap": 14, "outline": 2, "axis": 2, "axis_overhang": 6, "before_footer": 48, "below_footer": 49,
           "line_spacing": 1.3}
TITLE = "The copy back step in its two parts, and the histogram call through the reuse context."
SUBTITLE = ("Solid bars are medians of 20 warm calls of each build at 32 by 32 and dashed bars the forecast. "
            "Microseconds from zero, on one scale in both panels.")
PANELS = ("1. The copy back step of the wait build: the wait for the kernels, then the copy to the host.",
          "2. The histogram call: the probe build call, its forecast and the call through the reuse context.")
FOOTER = ("One session on one RTX\u00a04090 on December 16, 2026, with the forecast committed before its first "
          "sample. The tables of docs/cuda-split-results.md hold every size, and its check table every prediction.")
DASH = (0, (6, 4))


def points(root=ROOT):
    """The plotted values, rounded so the record reads the same on every machine."""
    numbers = report_cuda_split.analyse(report_cuda_split.load(root))
    copy_back = [{"workload": c[0], "distribution": c[1], "backend": c[2], "label": cost_model.LABELS[c], "side": SIDE,
                  "wait_ms": round(numbers["copy_back"][(*c, SIDE)]["wait"], 9),
                  "copy_ms": round(numbers["copy_back"][(*c, SIDE)]["copy"], 9)} for c in cost_model.CONDITIONS]
    context = [{"workload": c[0], "distribution": c[1], "backend": c[2], "label": cost_model.LABELS[c], "side": SIDE,
                "probe_call_ms": round(numbers["context"][(*c, SIDE)]["probe"], 9),
                "predicted_call_ms": round(report_cuda_split.find(numbers, "context", (*c, SIDE), "complete call")["predicted"], 9),
                "context_call_ms": round(numbers["context"][(*c, SIDE)]["context"], 9)} for c in report_cuda_split.HISTOGRAM]
    return {"copy_back": copy_back, "context": context}


def check_outputs(root=ROOT):
    record = json.loads((root / RECORD).read_text(encoding="utf-8"))
    if record["points"] != points(root) or record["new_measurement"] is not False:
        raise ValueError("Split figure values differ from the report")
    for name in SOURCES:
        if record["sources_sha256"][name] != ownership.digest(root / name, text=name in TEXT_SOURCES):
            raise ValueError("Split figure source changed: " + name)
    if record["palette"] != ownership.palette(root)["source"]:
        raise ValueError("Split figure palette source changed")
    for label, expected in ownership.FONT_HASHES.items():
        if record["typography"]["files"][label]["sha256"] != expected:
            raise ValueError("Split figure font identity changed: " + label)
    for name in INPUTS:
        if record["inputs_sha256_lf"][name] != ownership.digest(root / name, text=True):
            raise ValueError("Split figure input changed: " + name)
    if set(record["outputs_sha256"]) != set(FILES):
        raise ValueError("Wide and narrow PNG and SVG editions are required")
    for name, expected in record["outputs_sha256"].items():
        if ownership.digest(root / name) != expected:
            raise ValueError("Split figure output changed: " + name)
    # The page sizes its picture element from the layouts, so each PNG must have the recorded size.
    # The size sits in the IHDR chunk right after the signature, which needs no image library.
    for name in FILES:
        if name.endswith(".png"):
            layout = record["layouts"][Path(name).stem]
            head = (root / name).read_bytes()[:24]
            if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
                raise ValueError("Split figure is not a PNG: " + name)
            if (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")) != (layout["width"], layout["height"]):
                raise ValueError("Split figure size differs from its layout: " + name)
    return record


def us(value_ms):
    return f"{value_ms * 1000:.1f}"


def rows(data):
    """Each panel's rows: a condition label and its bars, each bar a list of segments and a value text."""
    copy_back = [(p["label"],
                  [([("fill", p["wait_ms"]), ("open", p["copy_ms"])],
                    f"wait {us(p['wait_ms'])}, copy {us(p['copy_ms'])}")]) for p in data["copy_back"]]
    context = [(p["label"],
                [([("open", p["probe_call_ms"])], f"probe build {us(p['probe_call_ms'])}"),
                 ([("dashed", p["predicted_call_ms"])], f"forecast {us(p['predicted_call_ms'])}"),
                 ([("fill", p["context_call_ms"])], f"context {us(p['context_call_ms'])}")]) for p in data["context"]]
    return [copy_back, context]


def draw(data, roles, faces, metrics, *, narrow, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    edition, space = EDITIONS[narrow], SPACING
    sizes, width, margin = edition["sizes_pt"], edition["width"], edition["margin"]
    pitch = space["line_spacing"]
    height = 4000
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=roles["canvas"])
    axes = figure.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    axes.axis("off")
    renderer = figure.canvas.get_renderer()
    scratch = axes.text(0, 0, "")
    texts = []

    def measure(value, size, face):
        scratch.set_text(value)
        scratch.set_fontproperties(faces[face](size))
        return scratch.get_window_extent(renderer).width

    def wrap(paragraph, size, face, room):
        lines, line = [], ""
        for word in paragraph.split():
            if measure(word, size, face) > room:
                raise ValueError("A chart label word exceeds its room: " + word)
            candidate = (line + " " + word).strip()
            if measure(candidate, size, face) <= room:
                line = candidate
            else:
                lines.append(line)
                line = word
        return lines + [line]

    def place(x, top, value, size, face, role, room):
        em = size / PT
        lines = wrap(value, size, face, room)
        first = top + metrics["ascent_em"] * em
        for index, line in enumerate(lines):
            texts.append(axes.text(x, first + index * pitch * em, line, va="baseline", ha="left",
                                   fontproperties=faces[face](size), color=roles[role]))
        return first + (len(lines) - 1) * pitch * em + metrics["descent_em"] * em

    def line_height(size):
        return (metrics["ascent_em"] + metrics["descent_em"]) * size / PT

    room = width - 2 * margin
    bottom = place(margin, margin, TITLE, sizes["title"], "Bold", "text", room)
    bottom = place(margin, bottom + space["title_to_subtitle"], SUBTITLE, sizes["subtitle"], "Regular", "muted", room)

    columns, gap = edition["columns"], edition["panel_gap"]
    panel_width = (room - (columns - 1) * gap) / columns
    body = sizes["body"]
    panels = rows(data)
    # One scale for both panels: the largest that leaves every value text inside its panel.
    scale = min((panel_width - space["value_gap"] - measure(text, body, "Regular")) / sum(v for _, v in segments)
                for panel in panels for _, bars in panel for segments, text in bars)
    if scale <= 0:
        raise ValueError("A value text leaves no room for its bar")
    panels_top = bottom + space["before_panels"]
    geometry, row_bottom = [], panels_top
    for index, (title, panel) in enumerate(zip(PANELS, panels)):
        column, row = index % columns, index // columns
        left = margin + column * (panel_width + gap)
        top = panels_top if row == 0 else row_bottom + gap
        y = place(left, top, title, sizes["panel_title"], "SemiBold", "text", panel_width) + space["title_to_rows"]
        for label, bars in panel:
            y = place(left, y, label, body, "Regular", "muted", panel_width) + space["label_to_bar"]
            bars_top = y
            for segments, text in bars:
                bars_bottom = y + space["bar"]
                x = left
                for kind, value in segments:
                    length = value * scale
                    inset = space["outline"] / 2
                    axes.add_patch(Rectangle((x + inset, y + inset), max(length - 2 * inset, 0.5),
                                             space["bar"] - 2 * inset, linewidth=space["outline"] * PT,
                                             edgecolor=roles["text"],
                                             facecolor=roles["text"] if kind == "fill" else roles["canvas"],
                                             linestyle=DASH if kind == "dashed" else "-", joinstyle="miter"))
                    x += length
                em = body / PT
                baseline = y + space["bar"] / 2 + (metrics["ascent_em"] - metrics["descent_em"]) * em / 2
                texts.append(axes.text(x + space["value_gap"], baseline, text, va="baseline", ha="left",
                                       fontproperties=faces["Regular"](body), color=roles["text"]))
                y += space["bar"] + space["bar_gap"]
            # The zero line, in border, beside this condition's bars only, clear of its label.
            axes.plot([left, left], [bars_top - space["axis_overhang"], bars_bottom + space["axis_overhang"]],
                      color=roles["border"], linewidth=space["axis"] * PT, solid_capstyle="butt", zorder=3)
            y += space["row_gap"] - space["bar_gap"]
        geometry.append({"panel": index + 1, "left": round(left, 3), "top": round(top, 3), "bottom": round(y, 3)})
        row_bottom = max(row_bottom, y)

    bottom = place(margin, row_bottom + space["before_footer"], FOOTER, sizes["footer"], "SemiBold", "muted", room)
    scratch.remove()
    height = int(-(-(bottom + space["below_footer"]) // 1))
    figure.set_size_inches(width / 100, height / 100)
    axes.set_ylim(height, 0)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    inverse = axes.transData.inverted()
    for label in texts:
        extent = label.get_window_extent(renderer)
        left, lower = inverse.transform((extent.x0, extent.y0))
        right, upper = inverse.transform((extent.x1, extent.y1))
        if left < margin - 0.5 or upper < 0 or right > width - margin + 0.5 or lower > height:
            raise ValueError("A chart label escaped its canvas: " + label.get_text())
    metadata = {"Description": json.dumps({"figure": "split probe steps", "new_measurement": False}, sort_keys=True)}
    figure.savefig(output.with_suffix(".png"), facecolor=roles["canvas"], metadata=metadata)
    svg_path = output.with_suffix(".svg")
    with svg_path.open("wb") as stream:
        figure.savefig(stream, format="svg", facecolor=roles["canvas"], metadata={**metadata, "Date": None})
    svg_path.write_bytes(svg_path.read_bytes().replace(b"\r\n", b"\n"))
    plt.close(figure)
    return {"width": width, "height": height, "margin": margin, "sizes_pt": sizes,
            "px_per_us": round(float(scale) / 1000, 6), "panels": geometry}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", type=Path, default=os.environ.get("HBR_FONT_DIR"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_outputs()
        print("Split figure values, sources and four committed exports match. No workload executed")
        return
    if args.font_dir is None:
        parser.error("Supply --font-dir or HBR_FONT_DIR. Fonts are never bundled")
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "hbr-split-v1"})
    data = points()
    faces, font_record, metrics = ownership.fonts(Path(args.font_dir))
    tokens = ownership.palette()
    layouts = {}
    for narrow in (False, True):
        name = EDITIONS[narrow]["name"]
        layouts[name] = draw(data, tokens["Obscur"], faces, metrics, narrow=narrow, output=ROOT / "docs" / name)
    record = {"schema_version": 1, "figure": "the copy back step split into the wait for the kernels and the copy, "
              "and the histogram call through the reuse context beside the probe build call and its forecast, "
              "at 32 by 32 from the split probe session", "new_measurement": False, "points": data,
              "sources_sha256": {name: ownership.digest(ROOT / name, text=name in TEXT_SOURCES) for name in SOURCES},
              "palette": tokens["source"], "palette_roles": ["canvas", "text", "muted", "border"],
              "renderer": "tools/render_split_figure.py", "matplotlib": matplotlib.__version__, "spacing_px": SPACING, "layouts": layouts,
              "typography": {"files": font_record, "vertical_metrics": metrics, "svg": "Outlined labels",
                             "font_binaries_distributed": False},
              "inputs_sha256_lf": {name: ownership.digest(ROOT / name, text=True) for name in INPUTS},
              "outputs_sha256": {name: ownership.digest(ROOT / name) for name in FILES}}
    (ROOT / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Rendered the split steps chart in two editions. No numerical or native work executed")


if __name__ == "__main__":
    main()
