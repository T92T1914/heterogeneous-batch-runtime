"""Render the generation 4 forecast against its measurement as an Obscur chart.

The points come from tools/report_cuda_gen4.py, which checks every input against its receipt.
Generation requires --font-dir or HBR_FONT_DIR with the pinned static Inter faces.
--check recomputes the points and reads the committed exports without loading plotting
libraries. No workload, native package or device is executed by this renderer.
"""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import report_cuda_gen4  # noqa: E402

_spec = importlib.util.spec_from_file_location("render_ownership_figure", ROOT / "tools" / "render_ownership_figure.py")
ownership = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ownership)

RECORD = report_cuda_gen4.FIGURE_RECORD
NAME = report_cuda_gen4.FIGURE
FILES = tuple(f"docs/{NAME}{suffix}" for suffix in (".png", ".svg", "-narrow.png", "-narrow.svg"))
SOURCES = ("docs/evidence/cost-model-forecast.json", "docs/evidence/cuda-gen4.csv",
           "docs/evidence/cuda-gen4-execution.json", "docs/evidence/baseline-cuda.csv")
INPUTS = (ownership.PALETTE, "tools/render_forecast_figure.py")
# Sources hashed as text with LF line ends, as the repository keeps them, so a copy with CRLF line
# ends reads the same.
TEXT_SOURCES = ("docs/evidence/cuda-gen4-execution.json",)
PT = ownership.PT
EDITIONS = {
    False: {"name": NAME, "width": 1800, "margin": 72, "columns": 3, "panel_gap": 78,
            "sizes_pt": {"title": 40, "subtitle": 30, "panel_title": 32, "body": 30, "footer": 30}},
    True: {"name": NAME + "-narrow", "width": 960, "margin": 48, "columns": 1, "panel_gap": 48,
           "sizes_pt": {"title": 40, "subtitle": 33, "panel_title": 34, "body": 33, "footer": 33}},
}
SPACING = {"title_to_subtitle": 16, "subtitle_to_key": 28, "key_gap": 40, "key_rows": 14, "key_mark": 44,
           "key_mark_gap": 14, "before_panels": 48, "title_to_plot": 20, "tick": 8, "tick_label": 10,
           "axis_label": 12, "before_footer": 48, "footer_lines": 14, "below_footer": 49, "frame": 2,
           "identity": 2.5, "band": 2, "stick": 1.5, "marker": 15, "key_marker": 22, "ring": 2,
           "line_spacing": 1.3}
TITLE = "The forecast against the generation 4 run."
SUBTITLE = "Each condition at its measured median, with a scaled and an unscaled forecast. Milliseconds, log scales."
KEY = (("dot", "scaled forecast"), ("ring", "unscaled forecast"), ("solid", "forecast equals measured"),
       ("dashed", "25 percent over or under"))
FOOTER = ("Forecast committed before the run. Medians of five warm samples on one RTX\u00a04090 at PCIe generation 4, "
          "measured on a working desktop. Every value is in the tables of docs/cuda-gen4-results.md.")
TICKS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10)
DASH = (0, (6, 4))


def points(root=ROOT):
    """The plotted values, rounded so the record reads the same on every machine."""
    entries = report_cuda_gen4.compare(report_cuda_gen4.load(root))
    return [{"model": e["model"], "workload": e["condition"][0], "distribution": e["condition"][1],
             "backend": e["condition"][2], "side": e["side"], "measured_ms": round(e["measured"], 9),
             "scaled_ms": round(e["forecasts"]["scaled"]["value"], 9),
             "unscaled_ms": round(e["forecasts"]["unscaled"]["value"], 9)} for e in entries]


def check_outputs(root=ROOT):
    record = json.loads((root / RECORD).read_text(encoding="utf-8"))
    if record["points"] != points(root) or record["new_measurement"] is not False:
        raise ValueError("Forecast figure points differ from the comparison")
    for name in SOURCES:
        if record["sources_sha256"][name] != ownership.digest(root / name, text=name in TEXT_SOURCES):
            raise ValueError("Forecast figure source changed: " + name)
    if record["palette"] != ownership.palette(root)["source"]:
        raise ValueError("Forecast figure palette source changed")
    for label, expected in ownership.FONT_HASHES.items():
        if record["typography"]["files"][label]["sha256"] != expected:
            raise ValueError("Forecast figure font identity changed: " + label)
    for name in INPUTS:
        if record["inputs_sha256_lf"][name] != ownership.digest(root / name, text=True):
            raise ValueError("Forecast figure input changed: " + name)
    if set(record["outputs_sha256"]) != set(FILES):
        raise ValueError("Wide and narrow PNG and SVG editions are required")
    for name, expected in record["outputs_sha256"].items():
        if ownership.digest(root / name) != expected:
            raise ValueError("Forecast figure output changed: " + name)
    # The page sizes its picture element from the layouts, so each PNG must have the recorded size.
    # The size sits in the IHDR chunk right after the signature, which needs no image library.
    for name in FILES:
        if name.endswith(".png"):
            layout = record["layouts"][Path(name).stem]
            head = (root / name).read_bytes()[:24]
            if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
                raise ValueError("Forecast figure is not a PNG: " + name)
            if (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")) != (layout["width"], layout["height"]):
                raise ValueError("Forecast figure size differs from its layout: " + name)
    return record


def limits(values):
    """Log10 limits padded a little past the data, and the ticks that fall inside them."""
    low = math.log10(min(values)) - 0.12
    high = math.log10(max(values)) + 0.12
    ticks = [t for t in TICKS if low <= math.log10(t) <= high]
    if len(ticks) > 4:
        ticks = [t for t in ticks if math.log10(t).is_integer()]
    return low, high, ticks


def tick_text(value):
    return f"{value:g}"


def draw(data, roles, faces, metrics, *, narrow, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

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

    def place(x, top, value, size, face, role, room, *, align="left"):
        em = size / PT
        lines = wrap(value, size, face, room)
        first = top + metrics["ascent_em"] * em
        for index, line in enumerate(lines):
            texts.append(axes.text(x, first + index * pitch * em, line, va="baseline", ha=align,
                                   fontproperties=faces[face](size), color=roles[role]))
        return first + (len(lines) - 1) * pitch * em + metrics["descent_em"] * em

    def line_height(size):
        return (metrics["ascent_em"] + metrics["descent_em"]) * size / PT

    room = width - 2 * margin
    bottom = place(margin, margin, TITLE, sizes["title"], "Bold", "text", room)
    bottom = place(margin, bottom + space["title_to_subtitle"], SUBTITLE, sizes["subtitle"], "Regular", "muted", room)

    # The key flows left to right and wraps by measured width.
    body, mark = sizes["body"], space["key_mark"]
    row_height = line_height(body)
    x, top = margin, bottom + space["subtitle_to_key"]
    for kind, label in KEY:
        item = mark + space["key_mark_gap"] + measure(label, body, "Regular")
        if x > margin and x + item > width - margin:
            x, top = margin, top + row_height + space["key_rows"]
        middle = top + row_height / 2
        if kind in ("dot", "ring"):
            axes.add_patch(Circle((x + mark / 2, middle), space["key_marker"] / 2, linewidth=space["ring"] * PT,
                                  edgecolor=roles["text"], facecolor=roles["text"] if kind == "dot" else roles["canvas"]))
        else:
            axes.plot([x, x + mark], [middle, middle], color=roles["text"] if kind == "solid" else roles["border"],
                      linewidth=(space["identity"] if kind == "solid" else space["band"]) * PT,
                      linestyle="-" if kind == "solid" else DASH, solid_capstyle="butt")
        place(x + mark + space["key_mark_gap"], top, label, body, "Regular", "text", room)
        x += item + space["key_gap"]
    bottom = top + row_height

    # Panels: one per model, side by side in the wide edition and stacked in the narrow one.
    columns, gap = edition["columns"], edition["panel_gap"]
    panel_width = (room - (columns - 1) * gap) / columns
    used = {t for model in report_cuda_gen4.MODEL_TITLES
            for t in limits([p[k] for p in data if p["model"] == model
                             for k in ("measured_ms", "scaled_ms", "unscaled_ms")])[2]}
    widest_tick = max(measure(tick_text(t), body, "Regular") for t in used)
    axis_band = line_height(body) + space["axis_label"]
    plot_side = panel_width - axis_band - widest_tick - space["tick"] - space["tick_label"]
    if not narrow:
        plot_side = min(plot_side, panel_width)
    else:
        plot_side = min(plot_side, 620)
    panels_top = bottom + space["before_panels"]
    geometry = []
    for index, model in enumerate(report_cuda_gen4.MODEL_TITLES):
        column = index % columns
        row = index // columns
        left_edge = margin + column * (panel_width + gap)
        panel_height = (line_height(sizes["panel_title"]) + space["title_to_plot"] + plot_side + space["tick"]
                        + space["tick_label"] + 2 * line_height(body) + space["axis_label"])
        top_edge = panels_top + row * (panel_height + gap)
        place(left_edge, top_edge, report_cuda_gen4.MODEL_TITLES[model], sizes["panel_title"], "SemiBold", "text",
              panel_width)
        plot_left = left_edge + axis_band + widest_tick + space["tick"] + space["tick_label"]
        plot_top = top_edge + line_height(sizes["panel_title"]) + space["title_to_plot"]
        chosen = [p for p in data if p["model"] == model]
        values = [p[k] for p in chosen for k in ("measured_ms", "scaled_ms", "unscaled_ms")]
        low, high, ticks = limits(values)

        def px(value, low=low, high=high, plot_left=plot_left):
            return plot_left + (math.log10(value) - low) / (high - low) * plot_side

        def py(value, low=low, high=high, plot_top=plot_top):
            return plot_top + plot_side - (math.log10(value) - low) / (high - low) * plot_side

        axes.add_patch(Rectangle((plot_left, plot_top), plot_side, plot_side, linewidth=space["frame"] * PT,
                                 edgecolor=roles["border"], facecolor="none", zorder=1))
        edge_low, edge_high = 10 ** low, 10 ** high
        axes.plot([px(edge_low), px(edge_high)], [py(edge_low), py(edge_high)], color=roles["text"],
                  linewidth=space["identity"] * PT, zorder=2, solid_capstyle="butt")
        for factor in (1 + report_cuda_gen4.MISS, 1 - report_cuda_gen4.MISS):
            start = max(edge_low, edge_low / factor)
            end = min(edge_high, edge_high / factor)
            axes.plot([px(start), px(end)], [py(start * factor), py(end * factor)], color=roles["border"],
                      linewidth=space["band"] * PT, linestyle=DASH, zorder=2)
        for p in chosen:
            x_at = px(p["measured_ms"])
            axes.plot([x_at, x_at], [py(p["scaled_ms"]), py(p["unscaled_ms"])], color=roles["border"],
                      linewidth=space["stick"] * PT, zorder=3, solid_capstyle="butt")
        for p in chosen:
            axes.add_patch(Circle((px(p["measured_ms"]), py(p["unscaled_ms"])), space["marker"] / 2,
                                  linewidth=space["ring"] * PT, edgecolor=roles["text"], facecolor=roles["canvas"],
                                  zorder=4))
        for p in chosen:
            axes.add_patch(Circle((px(p["measured_ms"]), py(p["scaled_ms"])), space["marker"] / 2,
                                  linewidth=space["ring"] * PT, edgecolor=roles["text"], facecolor=roles["text"],
                                  zorder=5))
        em = body / PT
        for t in ticks:
            x_at, y_at = px(t), py(t)
            axes.plot([x_at, x_at], [plot_top + plot_side, plot_top + plot_side + space["tick"]],
                      color=roles["border"], linewidth=space["frame"] * PT)
            axes.plot([plot_left - space["tick"], plot_left], [y_at, y_at], color=roles["border"],
                      linewidth=space["frame"] * PT)
            label_top = plot_top + plot_side + space["tick"] + space["tick_label"]
            texts.append(axes.text(x_at, label_top + metrics["ascent_em"] * em, tick_text(t), va="baseline",
                                   ha="center", fontproperties=faces["Regular"](body), color=roles["text"]))
            texts.append(axes.text(plot_left - space["tick"] - space["tick_label"],
                                   y_at + (metrics["ascent_em"] - metrics["descent_em"]) * em / 2, tick_text(t),
                                   va="baseline", ha="right", fontproperties=faces["Regular"](body),
                                   color=roles["text"]))
        x_label_top = plot_top + plot_side + space["tick"] + space["tick_label"] + line_height(body) + space["axis_label"]
        texts.append(axes.text(plot_left + plot_side / 2, x_label_top + metrics["ascent_em"] * em, "measured",
                               va="baseline", ha="center", fontproperties=faces["Regular"](body), color=roles["muted"]))
        texts.append(axes.text(left_edge + metrics["ascent_em"] * em, plot_top + plot_side / 2, "forecast",
                               va="baseline", ha="center", rotation=90, rotation_mode="anchor",
                               fontproperties=faces["Regular"](body), color=roles["muted"]))
        geometry.append({"model": model, "plot": [round(plot_left, 3), round(plot_top, 3), round(plot_side, 3)],
                         "log10_limits": [round(low, 6), round(high, 6)], "ticks": list(ticks)})
        bottom = max(bottom, x_label_top + line_height(body))

    bottom = place(margin, bottom + space["before_footer"], FOOTER, sizes["footer"], "SemiBold", "muted", room)
    scratch.remove()
    height = math.ceil(bottom + space["below_footer"])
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
    metadata = {"Description": json.dumps({"figure": "forecast against measurement", "new_measurement": False},
                                          sort_keys=True)}
    figure.savefig(output.with_suffix(".png"), facecolor=roles["canvas"], metadata=metadata)
    svg_path = output.with_suffix(".svg")
    with svg_path.open("wb") as stream:
        figure.savefig(stream, format="svg", facecolor=roles["canvas"], metadata={**metadata, "Date": None})
    svg_path.write_bytes(svg_path.read_bytes().replace(b"\r\n", b"\n"))
    plt.close(figure)
    return {"width": width, "height": height, "margin": margin, "sizes_pt": sizes, "panels": geometry}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", type=Path, default=os.environ.get("HBR_FONT_DIR"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_outputs()
        print("Forecast figure points, sources and four committed exports match; no workload executed")
        return
    if args.font_dir is None:
        parser.error("Supply --font-dir or HBR_FONT_DIR; fonts are never bundled")
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "hbr-forecast-v1"})
    data = points()
    faces, font_record, metrics = ownership.fonts(Path(args.font_dir))
    tokens = ownership.palette()
    layouts = {}
    for narrow in (False, True):
        name = EDITIONS[narrow]["name"]
        layouts[name] = draw(data, tokens["Obscur"], faces, metrics, narrow=narrow, output=ROOT / "docs" / name)
    record = {"schema_version": 1, "figure": "each forecast of docs/evidence/cost-model-forecast.json against the "
              "median the generation 4 run measured", "new_measurement": False, "points": data,
              "sources_sha256": {name: ownership.digest(ROOT / name, text=name in TEXT_SOURCES) for name in SOURCES},
              "palette": tokens["source"], "palette_roles": ["canvas", "text", "muted", "border"],
              "renderer": "tools/render_forecast_figure.py", "spacing_px": SPACING, "layouts": layouts,
              "typography": {"files": font_record, "vertical_metrics": metrics, "svg": "Outlined labels",
                             "font_binaries_distributed": False},
              "inputs_sha256_lf": {name: ownership.digest(ROOT / name, text=True) for name in INPUTS},
              "outputs_sha256": {name: ownership.digest(ROOT / name) for name in FILES}}
    (ROOT / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Rendered the forecast chart in two editions; no numerical or native work executed")


if __name__ == "__main__":
    main()
