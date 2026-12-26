"""Retained-data and static fallback checks. No model, native or browser work."""
import copy
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_site", ROOT / "tools/build_site.py")
site = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(site)


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.anchors = []
        self.assets = []
        self.rows = 0
        self.row_headings = 0
        self.captions = 0
        self.embedded = ""
        self.in_data = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise ValueError("duplicate page identity")
            self.ids.add(attrs["id"])
        if tag == "a":
            self.anchors.append(attrs["href"])
        if "src" in attrs:
            self.assets.append(attrs["src"])
        if tag == "link" and attrs.get("rel") == "stylesheet":
            self.assets.append(attrs["href"])
        if tag == "tr":
            self.rows += 1
        if tag == "th" and attrs.get("scope") == "row":
            self.row_headings += 1
        if tag == "caption":
            self.captions += 1
        if tag == "script" and attrs.get("id") == "evidence-data":
            self.in_data = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_data = False

    def handle_data(self, text):
        if self.in_data:
            self.embedded += text


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = site.build_data()
        cls.generated = site.outputs()
        cls.studies = {s["id"]: s for s in cls.data["experiments"]}

    def test_all_retained_conditions_and_sample_counts(self):
        expected = {"cpu": (27, 5), "cuda-baseline": (30, 5), "dispatch": (12, 5),
                    "reuse": (36, 24), "inference-cpu": (9, 20), "inference-cuda": (9, 20)}
        self.assertEqual(set(self.studies), set(expected))
        for name, (count, n) in expected.items():
            rows = self.studies[name]["rows"]
            self.assertEqual(len(rows), count)
            self.assertEqual({r["samples"] for r in rows}, {n})
            self.assertEqual(len({(r["condition"], r["method"]) for r in rows}), count)

    def test_reuse_actual_reference_values_and_cpu_small_win(self):
        rows = self.studies["reuse"]["rows"]
        large = {r["method"]: r for r in rows if r["condition"] == "1024:uniform"}
        self.assertAlmostEqual(large["cpu_optimized_2"]["median_ms"], .31800, places=8)
        self.assertAlmostEqual(large["cuda_simple_shared"]["median_ms"], .65315, places=8)
        self.assertAlmostEqual(large["cuda_reuse_shared"]["median_ms"], .27150, places=8)
        self.assertAlmostEqual(large["cuda_reuse_shared"]["kernel_ms"], .036816, places=5)
        small = {r["method"]: r["median_ms"] for r in rows if r["condition"] == "256:uniform"}
        self.assertLess(small["cpu_optimized_1"], min(v for k, v in small.items() if k.startswith("cuda")))
        self.assertEqual(len(self.studies["reuse"]["lifecycle"]), 24)

    def test_latest_calls_repeat_the_readme_table_with_date_and_revision(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        section = readme[readme.index("\n## Results\n"):readme.index("\n## Build and inspect\n")]
        lines = [[cell.strip().strip("`") for cell in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("|")]
        html = self.generated["web/index.html"]
        block = html[html.index('<section id="latest"'):html.index('<section id="explorer"')]
        rows = [re.findall(r"<t[hd][^>]*>([^<]*)</t[hd]>", row) for row in re.findall(r"<tr>(.*?)</tr>", block)]
        self.assertEqual(rows, [lines[0], *lines[2:]])
        self.assertEqual(len(rows), 7)

    def test_the_side_that_is_ahead_is_the_one_the_page_names(self):
        page = self.generated["web/index.html"]
        for sentence in ("At 32 by 32 and 256 by 256 the CPU was ahead for all three workloads.",
                         "At 1024 by 1024 the CPU was ahead for masked reduction and the plain histogram call, and CUDA for the stencil.",
                         "The build from before the changes has CUDA ahead for the stencil too. On September 29 the CPU was ahead there, and what changed that order between the two sessions is not known.",
                         "In September 2026, complete CUDA calls lost to CPU in every tested condition"):
            self.assertEqual(page.count(sentence), 1, sentence)
        calls = site.read_csv(ROOT, "docs/evidence/complete-call-calls.csv")
        for build in ("before", "after"):
            for side in ("32", "256", "1024"):
                for workload in site.WORKLOADS:
                    cpu, cuda = (site.statistics.median(float(r["host_total_ms"]) for r in calls if r["iteration"] != "0"
                        and (r["build"], r["workload"], r["side"], r["backend"], r["distribution"]) == (build, workload, side, path, "uniform"))
                        for path in ("cpu_optimized_2", "cuda_baseline"))
                    self.assertEqual(cuda < cpu, (workload, side) == ("stencil3x3", "1024"), (build, workload, side))
        september = {r["method"]: r["median_ms"] for r in self.studies["cuda-baseline"]["rows"] if r["condition"].startswith("stencil3x3:1024")}
        self.assertLess(september["cpu_optimized_2"], september["cuda"])

    def test_the_december_calls_state_the_load_the_receipt_holds(self):
        loads = site.read_json(ROOT, "docs/evidence/complete-call-execution.json")["loads"]
        processor, card = ([entry[key] for entry in loads if entry[key] is not None] for key in ("load_percent", "gpu_percent"))
        self.assertIn(f"the processor load read {min(processor)} to {max(processor)} percent and the graphics card "
                      f"{min(card)} to {max(card)} percent", self.generated["web/index.html"])

    def test_the_compiler_shares_are_the_ones_the_results_page_gives(self):
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in
                (ROOT / "docs/host-check-compilers-results.md").read_text(encoding="utf-8").splitlines() if line.startswith("| check finite |")]
        share = {row[1]: row[6] for row in rows if len(row) == 9}
        self.assertEqual(share["MSVC"], "100.0%")
        self.assertIn(f"saves {share['GCC']} and {share['Clang']} of the time it saves with MSVC at 1024 by 1024.", self.generated["web/index.html"])

    def test_a_day_is_the_one_in_utc(self):
        self.assertEqual(site.day("2026-12-25T22:54:42-06:00"), "December 26, 2026")

    def test_a_lost_complete_call_row_is_refused(self):
        calls = site.read_csv(ROOT, "docs/evidence/complete-call-calls.csv")
        receipt = site.read_json(ROOT, "docs/evidence/complete-call-execution.json")
        with self.assertRaisesRegex(ValueError, "incomplete complete call record"):
            site.latest_calls(calls[:-1], receipt, [], {})
        with self.assertRaisesRegex(ValueError, "incomplete complete call record"):
            site.latest_calls(calls, dict(receipt, status="failed"), [], {})
        lost = next(i for i, r in enumerate(calls) if r["side"] == "1024" and r["iteration"] == "1")
        with self.assertRaisesRegex(ValueError, "incomplete complete call condition"):
            site.latest_calls([dict(r, iteration="0") if i == lost else r for i, r in enumerate(calls)], receipt, [], {})
        with self.assertRaisesRegex(ValueError, "incomplete complete call condition"):
            site.latest_calls([dict(r, iteration="2") if i == lost else r for i, r in enumerate(calls)], receipt, [], {})

    def test_original_complete_call_loses_to_cpu_in_every_condition(self):
        study = self.studies["cuda-baseline"]
        for condition in study["conditions"]:
            rows = [r for r in study["rows"] if r["condition"] == condition["id"]]
            cpu = next(r["median_ms"] for r in rows if r["method"] == "cpu_optimized_2")
            self.assertTrue(all(cpu < r["median_ms"] for r in rows if r["method"].startswith("cuda")))

    def test_inference_negative_values_and_unmeasured_device_intervals(self):
        expected = {1: (.39140, .08870), 2: (.84625, .12975), 8: (2.22550, .33425)}
        for count, (cuda, cpu) in expected.items():
            rows = {r["method"]: r for r in self.studies["inference-cuda"]["rows"] if r["condition"] == str(count)}
            self.assertAlmostEqual(rows["cpp-reused"]["median_ms"], cuda, places=7)
            self.assertAlmostEqual(rows["python-cpu-reused"]["median_ms"], cpu, places=7)
            self.assertTrue(all(r["kernel_ms"] is None for r in rows.values()))
            self.assertLess(cpu, cuda)
        for study in self.studies.values():
            for row in study["rows"]:
                if row["method"].startswith("cpu") or study["id"] in ("cpu", "dispatch"):
                    self.assertIsNone(row["kernel_ms"])

    def test_dispatch_keeps_both_sources_and_original_gpu_identity(self):
        study = self.studies["dispatch"]
        self.assertEqual(study["source_revision"], "b2cb6a8370646bb9a044ad677c8d4551bb8d1161")
        self.assertEqual(study["comparative_source_revision"], "675bd82ad9f2ed25cda41835835a1074ebc88ace")
        self.assertEqual(self.studies["cuda-baseline"]["source_revision"], study["comparative_source_revision"])
        for condition in study["conditions"]:
            values = {r["method"]: r["median_ms"] for r in study["rows"] if r["condition"] == condition["id"]}
            for threads in (1, 2):
                self.assertLess(values[f"followup_{threads}"], values[f"original_{threads}"])

    def test_inference_full_outputs_and_misclassifications_are_retained(self):
        outputs = self.data["inference_outputs"]
        self.assertEqual(outputs["predictions"], [2,3,2,3,4,5,5,2])
        self.assertEqual(outputs["cuda_provider_events"], {"CUDAExecutionProvider":64})
        self.assertEqual(outputs["cpu_provider_events"], {"CPUExecutionProvider":64})
        self.assertEqual((outputs["rtol"], outputs["atol"]), (1e-5, 2e-5))
        for actual, expected in zip(outputs["logits"], outputs["reference_logits"], strict=True):
            self.assertEqual(len(actual), 10)
            for a, b in zip(actual, expected, strict=True):
                self.assertLessEqual(abs(a-b), 2e-5 + 1e-5*abs(b))
        self.assertEqual(len(self.data["memory"]["cuda"]), 8)

    def test_generated_outputs_are_exact_and_do_not_reacquire(self):
        for name, text in self.generated.items():
            self.assertEqual((ROOT / name).read_bytes(), text.encode("utf-8"))
        page = Page()
        page.feed(self.generated["web/index.html"])
        self.assertEqual(json.loads(page.embedded), self.data)
        self.assertTrue(all("/" not in asset and "http" not in asset for asset in page.assets))
        for anchor in page.anchors:
            if anchor.startswith("#"):
                self.assertIn(anchor[1:], page.ids)
            elif anchor.startswith("https:"):
                self.assertTrue(anchor == "https://github.com/T92T1914" or anchor.startswith("https://github.com/T92T1914/"))
            else:
                self.assertTrue((ROOT / "web" / anchor).is_file())
        self.assertEqual(page.row_headings, 6 + 123 + 36 + 8 + 80 + 16)
        self.assertEqual(page.captions, 1 + 6 + 3 + 1 + 1 + 2)

    def test_the_first_screen_names_the_project_before_any_control_or_notice(self):
        html = self.generated["web/index.html"]
        body = html[html.index("<body>"):]
        name = body.index("<h1>Heterogeneous Batch Runtime</h1>")
        lead = body.index('<p class="lead">Heterogeneous Batch Runtime runs three numerical workloads')
        self.assertLess(name, lead)
        for later in ("<nav", "<select", "TRANSLATION.md", "<main", "<section"):
            self.assertLess(lead, body.index(later), later)
        self.assertEqual(body.count("<h1"), 1)
        self.assertIn("<title>Heterogeneous Batch Runtime | Trinidy Farris</title>", html)
        nav = body[body.index("<nav"):body.index("</nav>")]
        for label in ("Source on GitHub", "More projects", "Read in another language"):
            self.assertIn(label, nav)
        self.assertLess(body.index('id="explorer"'), body.index('id="ownership"'))

    def test_both_pages_name_an_icon_drawn_only_in_obscur_roles(self):
        link = '<link rel="icon" href="favicon.svg" type="image/svg+xml">'
        for name in ("web/index.html", "web/record.html"):
            html = self.generated[name]
            self.assertEqual(html[:html.index("</head>")].count(link), 1, name)
            self.assertEqual(html.count('rel="icon"'), 1, name)
        text = (ROOT / "web/favicon.svg").read_text(encoding="utf-8")
        self.assertEqual(ElementTree.fromstring(text).tag, "{http://www.w3.org/2000/svg}svg")
        tokens = json.loads((ROOT / "docs/figure-tokens-obscur.json").read_text(encoding="utf-8"))["Obscur"]
        self.assertEqual(set(re.findall(r'(?:fill|stroke)="([^"]+)"', text)),
                         {tokens["canvas"], tokens["border"], tokens["text"], "none"})

    def test_build_and_rendering_notes_live_on_the_record_page(self):
        index, record = self.generated["web/index.html"], self.generated["web/record.html"]
        for note in ("Rendering provenance", "Local Inter", "analytics", "physically", "physical return",
                     "Cancellation intent", "For the later model batching capability"):
            self.assertNotIn(note, index, note)
        self.assertIn('<a href="record.html">Source and rendering record</a>', index)
        self.assertIn("<title>Source and rendering record | Heterogeneous Batch Runtime</title>", record)
        self.assertIn(site.SOURCE, record)
        for target in ("runtime-ownership-figure.json", "runtime-ownership-input.json", "evidence.json", "index.html"):
            self.assertIn(f'href="{target}"', record)
            self.assertTrue((ROOT / "web" / target).is_file(), target)
        page = Page()
        page.feed(record)
        self.assertTrue(page.anchors)
        for anchor in page.anchors:
            if anchor.startswith("#"):
                self.assertIn(anchor[1:], page.ids)
            elif anchor.startswith("https:"):
                self.assertTrue(anchor == "https://github.com/T92T1914" or anchor.startswith("https://github.com/T92T1914/"))
                for prefix in (site.link(""), site.REPO + "/blob/main/"):
                    if anchor.startswith(prefix):
                        self.assertTrue((ROOT / anchor[len(prefix):].split("#")[0]).is_file(), anchor)
            else:
                self.assertTrue((ROOT / "web" / anchor).is_file(), anchor)

    def test_links_at_the_source_pin_name_files_in_this_tree(self):
        page = Page()
        page.feed(self.generated["web/index.html"])
        prefix = site.link("")
        pinned = [anchor[len(prefix):].split("#")[0] for anchor in page.anchors if anchor.startswith(prefix)]
        self.assertIn("docs/limits.md", pinned)
        self.assertIn("docs/cost-model.md", pinned)
        self.assertIn("docs/cuda-gen4-results.md", pinned)
        for path in pinned:
            self.assertTrue((ROOT / path).is_file(), path)

    def test_retained_mutation_is_rejected_before_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pins = json.loads((ROOT / "web/source-pins.json").read_text())
            for path in ["web/source-pins.json", *pins["files"]]:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, root / path)
            path = root / "docs/evidence/reuse.csv"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "retained site input changed: docs/evidence/reuse.csv"):
                site.build_data(root)

    def test_incomplete_or_duplicate_inference_samples_reject(self):
        original = json.loads((ROOT / "docs/inference-cpu-reuse.json").read_text())
        changed = copy.deepcopy(original)
        first = next(i for i, r in enumerate(changed["rows"]) if r["phase"] == "sample")
        second = next(i for i, r in enumerate(changed["rows"]) if r["phase"] == "sample" and i != first and r["mode"] == changed["rows"][first]["mode"])
        changed["rows"][second]["sample"] = changed["rows"][first]["sample"]
        with self.assertRaisesRegex(ValueError, "missing or duplicate inference invocation"):
            site.inference_rows(changed)

    def test_theme_roles_are_exact_pinned_adapter(self):
        tokens = json.loads((ROOT / "web/theme-tokens.json").read_text())
        self.assertEqual(hashlib.sha256((ROOT / "web/theme-tokens.json").read_bytes()).hexdigest(), "889df65e0f4f4eea99a81c535d542e7332b537c000c332402a3ffa6a6cbb15b7")
        css = self.generated["web/appearance.css"]
        self.assertIn(':root{color-scheme:dark;', css)
        self.assertIn(':root[data-appearance=auto]', css)
        for theme in tokens["themes"].values():
            for role, value in theme.items():
                self.assertIn(f"--{role}:{value}", css)

    def test_ownership_figure_draws_only_obscur_roles(self):
        record = json.loads((ROOT / "docs/runtime-ownership-figure.json").read_text())
        palette = json.loads((ROOT / "docs/figure-tokens-obscur.json").read_text())
        self.assertEqual(record["palette"], palette["source"])
        allowed = {palette["Obscur"][role] for role in record["palette_roles"]}
        for value in allowed:
            self.assertTrue(value[1:3] == value[3:5] == value[5:7], value)
        for name in ("docs/runtime-ownership-obscur.svg", "docs/runtime-ownership-obscur-narrow.svg"):
            colors = set(re.findall(r"#[0-9a-fA-F]{6}\b", (ROOT / name).read_text()))
            self.assertTrue(colors, name)
            self.assertLessEqual({value.lower() for value in colors}, allowed, name)

    def test_figure_palette_rejects_a_hue(self):
        spec = importlib.util.spec_from_file_location("render_ownership_figure", ROOT / "tools/render_ownership_figure.py")
        renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(renderer)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "docs").mkdir()
            palette = json.loads((ROOT / "docs/figure-tokens-obscur.json").read_text())
            (root / "docs/figure-tokens-obscur.json").write_text(json.dumps(palette))
            self.assertEqual(renderer.palette(root)["Obscur"], palette["Obscur"])
            palette["Obscur"]["accent"] = "#b3c8d8"
            (root / "docs/figure-tokens-obscur.json").write_text(json.dumps(palette))
            with self.assertRaisesRegex(ValueError, "Obscur carries no hue: accent"):
                renderer.palette(root)

    def test_ownership_figure_dimensions_match_page(self):
        layouts = json.loads((ROOT / "docs/runtime-ownership-figure.json").read_text())["layouts"]
        wide, narrow = layouts["runtime-ownership-obscur"], layouts["runtime-ownership-obscur-narrow"]
        template = (ROOT / "web/index.template.html").read_text(encoding="utf-8")
        self.assertIn(f'srcset="runtime-ownership-obscur-narrow.png" width="{narrow["width"]}" height="{narrow["height"]}"', template)
        self.assertIn(f'width="{wide["width"]}" height="{wide["height"]}"></picture>', template)


if __name__ == "__main__":
    unittest.main()
