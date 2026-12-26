"""Check retained numerical benchmark rows and their published byte identities."""
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1] / 'docs' / 'evidence'
receipt = json.loads((root / 'execution.json').read_text(encoding='utf-8'))
for name, expected in receipt['artifact_sha256'].items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Retained evidence changed: {name}')
for name, count in [('baseline-cpu.csv',162),('followup-cpu.csv',162),('baseline-cuda.csv',180)]:
    with (root/name).open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=count:
        raise ValueError(f'Incomplete conditions in {name}')
    seen=set()
    groups={}
    references={}
    for row in rows:
        key=(row['workload'],row['side'],row.get('distribution',''),row['backend'],row.get('threads',''))
        identity=(*key,row['iteration'])
        if identity in seen:
            raise ValueError(f'Duplicate condition {identity}')
        seen.add(identity)
        groups.setdefault(key,set()).add(int(row['iteration']))
        for field in ('elapsed_ms','upload_ms','kernel_ms','download_ms','host_total_ms'):
            if field in row and (not math.isfinite(float(row[field])) or float(row[field])<0):
                raise ValueError(f'Invalid timing {name}: {field}')
        checksum=float(row['checksum'])
        if not math.isfinite(checksum):
            raise ValueError('Nonfinite output checksum')
        source_key=(row['workload'],row['side'],row.get('distribution',''))
        reference=references.setdefault(source_key,checksum)
        tolerance=1e-8 if row['workload']=='masked_reduce' else 1e-12
        if abs(checksum-reference)>tolerance:
            raise ValueError(f'Cross-backend output checksum differs: {source_key}')
    if any(values!=set(range(6)) for values in groups.values()):
        raise ValueError('Missing first-invocation or warm sample')
for check in receipt['local_verification']:
    if check['status']!='passed' or any(c['status']!='passed' or c['exit_code']!=0 for c in check['checks']):
        raise ValueError('Claimed local validation did not pass')
print('504 retained timing rows, artifact hashes and local verification summaries passed')

# The SYCL and CUDA comparison: two runs under docs/sycl-cuda-protocol.json. The second run's
# receipt is published. The first run's receipt recorded a local path and stays private, so its
# CSV is checked against the hash and source that receipt holds. The results page must carry,
# under each run's heading, the tables report_sycl_cuda.py makes from that run's CSV, the
# recorded hashes and revisions, and the headline range and pair count that follow from both.
spec = importlib.util.spec_from_file_location('report_sycl_cuda', Path(__file__).resolve().parent / 'report_sycl_cuda.py')
report_sycl_cuda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_sycl_cuda)
FIRST_SYCL_RUN = {'csv_sha256': '4d5ee831b4a92c18c83c8883f1e22eac4206a7a35ba176267dde3c533c475d79',
                  'source': '1c31bb781251e6561bb2e0a63c84b1b9ae357ff2'}
sycl_receipt = json.loads((root / 'sycl-cuda-execution.json').read_text(encoding='utf-8'))
sycl_bytes = (root / 'sycl-cuda.csv').read_bytes()
first_bytes = (root / 'sycl-cuda-attempt-1.csv').read_bytes()
if hashlib.sha256(sycl_bytes).hexdigest() != sycl_receipt['csv_sha256']:
    raise ValueError('Retained evidence changed: sycl-cuda.csv')
if hashlib.sha256(first_bytes).hexdigest() != FIRST_SYCL_RUN['csv_sha256']:
    raise ValueError('Retained evidence changed: sycl-cuda-attempt-1.csv')
if hashlib.sha256((root.parent / 'sycl-cuda-protocol.json').read_bytes()).hexdigest() != sycl_receipt['protocol_sha256']:
    raise ValueError('The SYCL and CUDA protocol changed after its runs')
if sycl_receipt['status'] != 'passed' or sycl_receipt['exit_code'] != 0:
    raise ValueError('The SYCL and CUDA run did not pass')
sycl_rows = list(csv.DictReader(sycl_bytes.decode('utf-8-sig').splitlines()))
first_rows = list(csv.DictReader(first_bytes.decode('utf-8-sig').splitlines()))
results_page = (root.parent / 'sycl-cuda-results.md').read_text(encoding='utf-8')
sections = {}
for part in ('\n' + results_page).split('\n## ')[1:]:
    heading, _, body = part.partition('\n')
    sections[heading] = body
for heading, tables in (('Second run', report_sycl_cuda.report(sycl_rows, sycl_receipt)),
                        ('First run', report_sycl_cuda.report(first_rows))):
    if tables not in sections.get(heading, ''):
        raise ValueError(f'The SYCL and CUDA results page differs from its samples under {heading}')
for value in (FIRST_SYCL_RUN['csv_sha256'], FIRST_SYCL_RUN['source'], sycl_receipt['csv_sha256'], sycl_receipt['source'],
              sycl_receipt['binary_sha256'], sycl_receipt['protocol_sha256'], sycl_receipt['protocol_commit']):
    if value not in results_page:
        raise ValueError(f'The SYCL and CUDA results page does not cite {value}')
gaps, slower = [], []
for rows in (first_rows, sycl_rows):
    runs = report_sycl_cuda.validate(rows)
    stats = report_sycl_cuda.summarize(runs)
    for side in report_sycl_cuda.SIDES:
        for workload in report_sycl_cuda.WORKLOADS:
            cuda, sycl = stats[(side, workload, 'cuda')]['host_ms'], stats[(side, workload, 'sycl')]['host_ms']
            gaps.append(100 * (1 - sycl['median'] / cuda['median']))
            pairs = zip(runs[(side, workload, 'cuda')][1:], runs[(side, workload, 'sycl')][1:])
            slower.append(sum(float(s['host_ms']) > float(c['host_ms']) for c, s in pairs))
headline = (f'The gap was between {min(gaps):.1f} and {max(gaps):.1f} percent of the CUDA median.',
            f'between {min(slower)} and {max(slower)} of the {report_sycl_cuda.PROTOCOL["warm_samples"]} back to back pairs had SYCL slower')
if any(text not in results_page for text in headline):
    raise ValueError(f'The SYCL and CUDA results page headline differs from its samples: {headline}')
print(f'{len(sycl_rows)} and {len(first_rows)} SYCL and CUDA rows, the receipt, the unchanged protocol, the results tables and the page citations passed')

# The pinned input run under docs/pinned-protocol.json as amended on 2026-11-24. Its receipt is
# published. The results page must carry under its Results heading the tables report_pinned.py
# makes from the samples and the receipt, the recorded hashes and revisions, and the headline
# numbers that follow from the samples.
spec = importlib.util.spec_from_file_location('report_pinned', Path(__file__).resolve().parent / 'report_pinned.py')
report_pinned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_pinned)
pinned_receipt = json.loads((root / 'pinned-execution.json').read_text(encoding='utf-8'))
pinned_bytes = (root / 'pinned.csv').read_bytes()
if hashlib.sha256(pinned_bytes).hexdigest() != pinned_receipt['csv_sha256']:
    raise ValueError('Retained evidence changed: pinned.csv')
if hashlib.sha256((root.parent / 'pinned-protocol.json').read_bytes()).hexdigest() != pinned_receipt['protocol_sha256']:
    raise ValueError('The pinned protocol changed after its run')
if pinned_receipt['status'] != 'passed' or pinned_receipt['exit_code'] != 0:
    raise ValueError('The pinned run did not pass')
pinned_rows = list(csv.DictReader(pinned_bytes.decode('utf-8-sig').splitlines()))
pinned_page = (root.parent / 'pinned-results.md').read_text(encoding='utf-8')
pinned_sections = {}
for part in ('\n' + pinned_page).split('\n## ')[1:]:
    heading, _, body = part.partition('\n')
    pinned_sections[heading] = body
if report_pinned.report(pinned_rows, pinned_receipt) not in pinned_sections.get('Results', ''):
    raise ValueError('The pinned results page differs from its samples')
for value in (pinned_receipt['csv_sha256'], pinned_receipt['source'], pinned_receipt['binary_sha256'],
              pinned_receipt['protocol_sha256'], pinned_receipt['protocol_commit']):
    if value not in pinned_page:
        raise ValueError(f'The pinned results page does not cite {value}')
pinned_runs, _ = report_pinned.validate(pinned_rows)
pinned_pairs = report_pinned.paired(pinned_runs)
if any(not p['all']['p25'] <= 1 <= p['all']['p75'] for p in pinned_pairs.values()):
    raise ValueError('The pinned results page says every middle half of the paired ratios includes 1')
ratios = [p['all']['median'] for p in pinned_pairs.values()]
pinned_slower = [sum(float(b['host_ms']) > float(a['host_ms'])
                     for a, b in zip(pinned_runs[(side, workload, 'pageable')][1:], pinned_runs[(side, workload, 'pinned')][1:]))
                 for side, workload in pinned_pairs]
warm = report_pinned.PROTOCOL['warm_samples']
headline = (f'the median of the {warm} paired ratios was between {min(ratios):.3f} and {max(ratios):.3f}',
            f'between {min(pinned_slower)} and {max(pinned_slower)} of the {warm} back to back pairs had the pinned call slower')
if any(text not in pinned_page for text in headline):
    raise ValueError(f'The pinned results page headline differs from its samples: {headline}')
print(f'{len(pinned_rows)} pinned rows, the receipt, the unchanged protocol, the results tables, the page citations and the headline passed')

# The same plan again at PCIe generation 4 under docs/pinned-gen4-protocol.json. Its receipt holds
# the link readings, which report_pinned.py checks against the protocol's link before it makes the
# tables. The results page must also carry, under its comparison heading, the table that sets each
# condition of the generation 3 run beside this one.
gen4_receipt = json.loads((root / 'pinned-gen4-execution.json').read_text(encoding='utf-8'))
gen4_bytes = (root / 'pinned-gen4.csv').read_bytes()
if hashlib.sha256(gen4_bytes).hexdigest() != gen4_receipt['csv_sha256']:
    raise ValueError('Retained evidence changed: pinned-gen4.csv')
if hashlib.sha256((root.parent / 'pinned-gen4-protocol.json').read_bytes()).hexdigest() != gen4_receipt['protocol_sha256']:
    raise ValueError('The pinned generation 4 protocol changed after its run')
if gen4_receipt['status'] != 'passed' or gen4_receipt['exit_code'] != 0:
    raise ValueError('The pinned generation 4 run did not pass')
gen4_protocol = json.loads((root.parent / 'pinned-gen4-protocol.json').read_text(encoding='utf-8'))
if gen4_receipt['pcie_link'] != {'generation': gen4_protocol['pcie_link']['generation'],
                                 'width': gen4_protocol['pcie_link']['width']}:
    raise ValueError('The pinned generation 4 receipt names another link than its protocol')
gen4_rows = list(csv.DictReader(gen4_bytes.decode('utf-8-sig').splitlines()))
gen4_page = (root.parent / 'pinned-gen4-results.md').read_text(encoding='utf-8')
gen4_sections = {}
for part in ('\n' + gen4_page).split('\n## ')[1:]:
    heading, _, body = part.partition('\n')
    gen4_sections[heading] = body
if report_pinned.report(gen4_rows, gen4_receipt) not in gen4_sections.get('Results', ''):
    raise ValueError('The pinned generation 4 results page differs from its samples')
if (report_pinned.compare(pinned_rows, gen4_rows, 'generation 3', 'generation 4')
        not in gen4_sections.get('Beside the generation 3 run', '')):
    raise ValueError('The pinned generation 4 comparison differs from the samples of both runs')
for value in (gen4_receipt['csv_sha256'], gen4_receipt['source'], gen4_receipt['binary_sha256'],
              gen4_receipt['protocol_sha256'], gen4_receipt['protocol_commit']):
    if value not in gen4_page:
        raise ValueError(f'The pinned generation 4 results page does not cite {value}')
gen4_runs, _ = report_pinned.validate(gen4_rows)
gen4_pairs = report_pinned.paired(gen4_runs)
if any(not p['all']['p25'] <= 1 <= p['all']['p75'] for p in gen4_pairs.values()):
    raise ValueError('The pinned generation 4 page says every middle half of the paired ratios includes 1')
gen4_link = gen4_receipt['pcie_link_readings']
if any((r['gen_current'], r['width_current'], r['gen_max'], r['width_max']) != (4, 16, 4, 16) for r in gen4_link):
    raise ValueError('The pinned generation 4 page says every link reading was generation 4 with 16 lanes')
gen4_ratios = [p['all']['median'] for p in gen4_pairs.values()]
gen4_slower = [sum(float(b['host_ms']) > float(a['host_ms'])
                   for a, b in zip(gen4_runs[(side, workload, 'pageable')][1:], gen4_runs[(side, workload, 'pinned')][1:]))
               for side, workload in gen4_pairs]
headline = (f'the median of the {warm} paired ratios was between {min(gen4_ratios):.3f} and {max(gen4_ratios):.3f}',
            f'between {min(gen4_slower)} and {max(gen4_slower)} of the {warm} back to back pairs had the pinned call slower',
            f'All {len(gen4_link)} readings gave generation 4 with 16 lanes')
if any(text not in gen4_page for text in headline):
    raise ValueError(f'The pinned generation 4 page headline differs from its samples: {headline}')
print(f'{len(gen4_rows)} pinned generation 4 rows, the receipt and its link readings, the unchanged protocol, '
      'the results and comparison tables, the page citations and the headline passed')

# The fixed cost probe under docs/cuda-probe-protocol.json: eight blocks of the call build and the
# probe build, every call of both, every step of each probe call, and the receipt with its link
# readings. The receipt must show the protocol committed before the session started. The
# generation 4 page below is made from these files, and the hashes of both CSV files and of the
# receipt are pinned here as well.
# A changed CSV with a receipt rewritten to match still fails, and so does a changed reading, date
# or protocol hash in the receipt. The receipt is hashed with LF line ends, as git keeps it.
CUDA_PROBE_SHA256 = {'cuda-probe-calls.csv': 'c4487d3187268d502e4f98f76d483b5f2538cefc75f0d3100d7a20db2c6e15d1',
                     'cuda-probe-steps.csv': '91ea37c210edcf99f3219b8b5a2d040d3b14a5e8d8c176455db8497540866e34',
                     'cuda-probe-execution.json': '17c55f0886577ba2ec5e4ec629c120db7d249f0deb8b5c051b2e49fd2858b7a1'}
spec = importlib.util.spec_from_file_location('run_cuda_probe', Path(__file__).resolve().parent / 'run_cuda_probe.py')
run_cuda_probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cuda_probe)
probe_files = {name: (root / name).read_bytes() for name in CUDA_PROBE_SHA256}
probe_files['cuda-probe-execution.json'] = probe_files['cuda-probe-execution.json'].replace(b'\r\n', b'\n')
if hashlib.sha256(probe_files['cuda-probe-execution.json']).hexdigest() != CUDA_PROBE_SHA256['cuda-probe-execution.json']:
    raise ValueError('Retained evidence changed: cuda-probe-execution.json')
probe_receipt = json.loads(probe_files['cuda-probe-execution.json'].decode('utf-8'))
for name, key in (('cuda-probe-calls.csv', 'calls_sha256'), ('cuda-probe-steps.csv', 'steps_sha256')):
    if not (hashlib.sha256(probe_files[name]).hexdigest() == probe_receipt[key] == CUDA_PROBE_SHA256[name]):
        raise ValueError(f'Retained evidence changed: {name}')
probe_protocol_path = root.parent / 'cuda-probe-protocol.json'
if hashlib.sha256(probe_protocol_path.read_bytes()).hexdigest() != probe_receipt['protocol_sha256']:
    raise ValueError('The probe protocol changed after its run')
probe_protocol = json.loads(probe_protocol_path.read_text(encoding='utf-8'))
probe_blocks = probe_receipt['blocks']
if (probe_receipt['status'] != 'passed' or probe_receipt['source_unchanged'] is not True
        or probe_receipt['desktop_load_confirmed'] is not True
        or 'no work to do' not in probe_receipt['build_dry_run']
        or [b['index'] for b in probe_blocks] != list(range(len(probe_protocol['blocks'])))
        or [b['build'] for b in probe_blocks] != probe_protocol['blocks']
        or any(type(b['exit_code']) is not int or b['exit_code'] != 0 for b in probe_blocks)):
    raise ValueError('The probe session did not pass')
if not datetime.fromisoformat(probe_receipt['protocol_committed_utc']) < datetime.fromisoformat(probe_receipt['started_utc']):
    raise ValueError('The probe protocol was not committed before the session started')
probe_link = probe_protocol['pcie_link']
if probe_receipt['pcie_link'] != {'generation': probe_link['generation'], 'width': probe_link['width']}:
    raise ValueError('The probe receipt names another link than its protocol')
probe_calls = list(csv.DictReader(probe_files['cuda-probe-calls.csv'].decode('utf-8').splitlines()))
probe_steps = list(csv.DictReader(probe_files['cuda-probe-steps.csv'].decode('utf-8').splitlines()))
run_cuda_probe.validate_session(probe_calls, probe_steps, probe_protocol)
# Inside the probe build the steps of a call end at the point the call's own timing ends, so they
# sum to its host_total_ms short of one clock read. The protocol's line for that is 0.01 ms. It
# would keep a session with a call over the line and report that call. This session has none, with
# a largest gap of 0.10 us, so here a call over the line means a changed file.
probe_sums = {}
for row in probe_steps:
    call = (row['block'], row['workload'], row['side'], row['distribution'], row['backend'], row['iteration'])
    probe_sums[call] = probe_sums.get(call, 0) + int(row['ns'])
probe_hosts = {(r['block'], r['workload'], r['side'], r['distribution'], r['backend'], r['iteration']): float(r['host_total_ms'])
               for r in probe_calls if r['build'] == 'probe' and r['backend'] != 'cpu_optimized_2'}
if probe_sums.keys() != probe_hosts.keys() or any(abs(probe_hosts[c] - ns / 1e6) > 0.01 for c, ns in probe_sums.items()):
    raise ValueError('The steps of a probe call do not add up to its host_total_ms')
# Raises unless every probe block printed one valid line of each calibration.
run_cuda_probe.calibration(probe_receipt)
probe_readings = probe_receipt['pcie_link_readings']
probe_phases = ['before', 'during', 'after']
probe_marked = [r['block'] for r in probe_readings if r['phase'] == 'during' and r['block'] is not None]
if any(r['phase'] not in probe_phases for r in probe_readings) or not (
        probe_readings and probe_readings[0]['phase'] == 'before' and probe_readings[-1]['phase'] == 'after'
        and all(probe_phases.index(a['phase']) <= probe_phases.index(b['phase'])
                for a, b in zip(probe_readings, probe_readings[1:]))
        and all(r['block'] is None for r in probe_readings if r['phase'] != 'during')
        and probe_marked == sorted(probe_marked)
        and all(type(b) is int and 0 <= b < len(probe_blocks) for b in probe_marked)):
    raise ValueError('The probe link readings do not cover the session from before to after in block order')
probe_problem = (report_pinned.link_problem(probe_readings, probe_link['generation'], probe_link['width'])
                 or run_cuda_probe.run_cuda_gen4.watch_problem(probe_receipt.get('pcie_link_watch_errors', []), probe_readings,
                                                               probe_receipt.get('pcie_link_unread', []),
                                                               probe_link['generation'], probe_link['width']))
if probe_problem:
    raise ValueError(probe_problem)
print(f'{len(probe_blocks)} probe blocks with {len(probe_calls)} calls and {len(probe_steps)} steps, the step sums, '
      f'the receipt and its {len(probe_readings)} link readings, the protocol commit before the session '
      'and the unchanged protocol passed')

# The September CUDA protocol again at PCIe generation 4 under docs/cuda-gen4-protocol.json. The
# receipt holds every link reading and names the forecast committed before the run. This checks
# the samples, the receipt, the unchanged protocol and the unchanged forecast. The September files
# are checked above with execution.json. The CSV's hash stays pinned here as well as cited by the
# results page below, so a changed CSV with its receipt and page rewritten to match still fails.
# The receipt's hash is pinned too, with LF line ends as the repository keeps it, so a changed link
# reading, or a protocol hash rewritten to match a loosened protocol, fails here first.
CUDA_GEN4_CSV_SHA256 = '24c6d42a4fbd03658ecde59a82bbb3fae4e93e537cf265712ebcd8b10e83b260'
CUDA_GEN4_RECEIPT_SHA256 = '7fcb03d48af5e6d5159223d22fa3601183efd3e45461896e931f08fc57826c8a'
spec = importlib.util.spec_from_file_location('run_cuda_gen4', Path(__file__).resolve().parent / 'run_cuda_gen4.py')
run_cuda_gen4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cuda_gen4)
cuda_gen4_receipt_bytes = (root / 'cuda-gen4-execution.json').read_bytes().replace(b'\r\n', b'\n')
if hashlib.sha256(cuda_gen4_receipt_bytes).hexdigest() != CUDA_GEN4_RECEIPT_SHA256:
    raise ValueError('Retained evidence changed: cuda-gen4-execution.json')
cuda_gen4_receipt = json.loads(cuda_gen4_receipt_bytes.decode('utf-8'))
cuda_gen4_bytes = (root / 'cuda-gen4.csv').read_bytes()
if not (hashlib.sha256(cuda_gen4_bytes).hexdigest() == cuda_gen4_receipt['csv_sha256'] == CUDA_GEN4_CSV_SHA256):
    raise ValueError('Retained evidence changed: cuda-gen4.csv')
cuda_gen4_protocol_path = root.parent / 'cuda-gen4-protocol.json'
if hashlib.sha256(cuda_gen4_protocol_path.read_bytes()).hexdigest() != cuda_gen4_receipt['protocol_sha256']:
    raise ValueError('The CUDA generation 4 protocol changed after its run')
if hashlib.sha256((root / 'cost-model-forecast.json').read_bytes()).hexdigest() != cuda_gen4_receipt['forecast_sha256']:
    raise ValueError('The forecast changed after the CUDA generation 4 run')
if (cuda_gen4_receipt['status'] != 'passed' or type(cuda_gen4_receipt['exit_code']) is not int
        or cuda_gen4_receipt['exit_code'] != 0
        or cuda_gen4_receipt['source_unchanged'] is not True or cuda_gen4_receipt['desktop_load_confirmed'] is not True):
    raise ValueError('The CUDA generation 4 run did not pass')
cuda_gen4_protocol = json.loads(cuda_gen4_protocol_path.read_text(encoding='utf-8'))
cuda_gen4_link = cuda_gen4_protocol['pcie_link']
if cuda_gen4_receipt['pcie_link'] != {'generation': cuda_gen4_link['generation'], 'width': cuda_gen4_link['width']}:
    raise ValueError('The CUDA generation 4 receipt names another link than its protocol')
run_cuda_gen4.validate(list(csv.DictReader(cuda_gen4_bytes.decode('utf-8-sig').splitlines())), cuda_gen4_protocol)
cuda_gen4_readings = cuda_gen4_receipt['pcie_link_readings']
cuda_gen4_phases = ['before', 'during', 'after']
if any(r['phase'] not in cuda_gen4_phases for r in cuda_gen4_readings) or not (
        cuda_gen4_readings and cuda_gen4_readings[0]['phase'] == 'before' and cuda_gen4_readings[-1]['phase'] == 'after'
        and all(cuda_gen4_phases.index(a['phase']) <= cuda_gen4_phases.index(b['phase'])
                for a, b in zip(cuda_gen4_readings, cuda_gen4_readings[1:]))):
    raise ValueError('The CUDA generation 4 link readings do not cover the run from before to after')
cuda_gen4_problem = (report_pinned.link_problem(cuda_gen4_readings, cuda_gen4_link['generation'], cuda_gen4_link['width'])
                     or run_cuda_gen4.watch_problem(cuda_gen4_receipt.get('pcie_link_watch_errors', []), cuda_gen4_readings,
                                                    cuda_gen4_receipt.get('pcie_link_unread', []),
                                                    cuda_gen4_link['generation'], cuda_gen4_link['width']))
if cuda_gen4_problem:
    raise ValueError(cuda_gen4_problem)
print(f'{cuda_gen4_protocol["run_rows"]} CUDA generation 4 rows, the receipt and its {len(cuda_gen4_readings)} link readings, '
      'the unchanged protocol and the unchanged forecast passed')

# The results page that sets each forecast beside this run's medians, its check table and its
# figure are made by tools/report_cuda_gen4.py and tools/render_forecast_figure.py from the
# forecast, the samples, the receipt and the September samples. Its section on the fixed cost
# comes from tools/report_cuda_probe.py and the probe session checked above. report_cuda_gen4.py
# repeats the input checks above and checks the forecast against tools/cost_model.py, so any of
# those files changing without the page, or the page changing without them, fails here.
spec = importlib.util.spec_from_file_location('report_cuda_gen4', Path(__file__).resolve().parent / 'report_cuda_gen4.py')
report_cuda_gen4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_cuda_gen4)
forecast_page, forecast_table = report_cuda_gen4.outputs()
if (root.parent / 'cuda-gen4-results.md').read_text(encoding='utf-8') != forecast_page:
    raise ValueError('The generation 4 forecast page differs from the forecast, the samples and the probe session')
if (root / 'cuda-gen4-forecast-check.csv').read_text(encoding='utf-8') != forecast_table:
    raise ValueError('The generation 4 forecast check table differs from the forecast and the samples')
spec = importlib.util.spec_from_file_location('render_forecast_figure', Path(__file__).resolve().parent / 'render_forecast_figure.py')
render_forecast_figure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_forecast_figure)
render_forecast_figure.check_outputs()
for value in (CUDA_GEN4_CSV_SHA256, cuda_gen4_receipt['source'], cuda_gen4_receipt['protocol_commit'],
              cuda_gen4_receipt['forecast_commit'], cuda_gen4_receipt['forecast_sha256'], cuda_gen4_receipt['binary_sha256'],
              probe_receipt['source'], probe_receipt['protocol_commit']):
    if value not in forecast_page:
        raise ValueError(f'The generation 4 forecast page does not cite {value}')
# The README cites the page in two sentences, each made from the same comparison as the page.
forecast_data = report_cuda_gen4.load()
readme = (root.parents[1] / 'README.md').read_text(encoding='utf-8')
for sentence in report_cuda_gen4.readme_sentences(forecast_data, report_cuda_gen4.compare(forecast_data)):
    if sentence not in readme:
        raise ValueError(f'The README does not say what the generation 4 forecast page shows: {sentence}')
print('108 forecasts beside the generation 4 medians and the fixed cost probe: the page, the check table, the figure, '
      'the page citations and the README sentences passed')

# The split probe under docs/cuda-split-protocol.json: sixteen blocks of the call build and of three
# probe builds, the probe build of the session above, the wait build and the context build, every
# call of all four, every step of each probe call, and the receipt with its link readings. The
# forecast came in the same commit as the protocol, so the receipt must show that commit made
# before the session started, and the forecast file must still be the one the session ran against.
# The hashes of both CSV files and of the receipt are pinned here, the receipt with LF line ends
# as git keeps it.
CUDA_SPLIT_SHA256 = {'cuda-split-calls.csv': '90c3eb3034afe762a1f8ab795a6d1ae993de45c56cb8c970a59612a81c8b9ade',
                     'cuda-split-steps.csv': 'b6caf8d8df68d2a65f64a6e49bad8fe77f37e39cb0079b539dc821d830d60f25',
                     'cuda-split-execution.json': '5f16190bf1e93b01244ce552d3d93a233f6a531a3d7834ea19a2fafec66b8621'}
CUDA_SPLIT_STEPPED = ('probe', 'wait', 'context')
split_files = {name: (root / name).read_bytes() for name in CUDA_SPLIT_SHA256}
split_files['cuda-split-execution.json'] = split_files['cuda-split-execution.json'].replace(b'\r\n', b'\n')
if hashlib.sha256(split_files['cuda-split-execution.json']).hexdigest() != CUDA_SPLIT_SHA256['cuda-split-execution.json']:
    raise ValueError('Retained evidence changed: cuda-split-execution.json')
split_receipt = json.loads(split_files['cuda-split-execution.json'].decode('utf-8'))
for name, key in (('cuda-split-calls.csv', 'calls_sha256'), ('cuda-split-steps.csv', 'steps_sha256')):
    if not (hashlib.sha256(split_files[name]).hexdigest() == split_receipt[key] == CUDA_SPLIT_SHA256[name]):
        raise ValueError(f'Retained evidence changed: {name}')
split_protocol_path = root.parent / 'cuda-split-protocol.json'
if hashlib.sha256(split_protocol_path.read_bytes()).hexdigest() != split_receipt['protocol_sha256']:
    raise ValueError('The split protocol changed after its run')
if hashlib.sha256((root / 'cuda-split-forecast.json').read_bytes()).hexdigest() != split_receipt['forecast_sha256']:
    raise ValueError('The split forecast changed after its run')
split_protocol = json.loads(split_protocol_path.read_text(encoding='utf-8'))
split_blocks = split_receipt['blocks']
if (split_receipt['status'] != 'passed' or split_receipt['source_unchanged'] is not True
        or split_receipt['desktop_load_confirmed'] is not True
        or 'no work to do' not in split_receipt['build_dry_run']
        or [b['index'] for b in split_blocks] != list(range(len(split_protocol['blocks'])))
        or [b['build'] for b in split_blocks] != split_protocol['blocks']
        or any(type(b['exit_code']) is not int or b['exit_code'] != 0 for b in split_blocks)
        or list(split_receipt['binary_sha256']) != run_cuda_probe.builds_of(split_protocol)):
    raise ValueError('The split session did not pass')
if not (split_receipt['forecast_commit'] == split_receipt['protocol_commit']
        and datetime.fromisoformat(split_receipt['protocol_committed_utc']) < datetime.fromisoformat(split_receipt['started_utc'])):
    raise ValueError('The split protocol and forecast were not committed before the session started')
# The driver must read as a version number, not as a failed nvidia-smi call, and the scheduling
# reading must be the meaning tools/run_cuda_split.py gives its registry value.
split_scheduling = split_receipt['gpu_scheduling']
if not (re.fullmatch(r'\d+\.\d+', split_receipt['driver_version'])
        and split_scheduling.get('reading') == {2: 'on', 1: 'off', None: 'not set'}.get(split_scheduling.get('registry_value'))):
    raise ValueError('The split receipt does not record the driver and the GPU scheduling setting')
split_link = split_protocol['pcie_link']
if split_receipt['pcie_link'] != {'generation': split_link['generation'], 'width': split_link['width']}:
    raise ValueError('The split receipt names another link than its protocol')
split_calls = list(csv.DictReader(split_files['cuda-split-calls.csv'].decode('utf-8').splitlines()))
split_steps = list(csv.DictReader(split_files['cuda-split-steps.csv'].decode('utf-8').splitlines()))
run_cuda_probe.validate_session(split_calls, split_steps, split_protocol)
# In every probe build the steps of a call end at the point the call's own timing ends, under the
# same 0.01 ms line as the session above. This session has no call over it, so here a call over
# the line means a changed file.
split_sums = {}
for row in split_steps:
    call = (row['block'], row['workload'], row['side'], row['distribution'], row['backend'], row['iteration'])
    split_sums[call] = split_sums.get(call, 0) + int(row['ns'])
split_hosts = {(r['block'], r['workload'], r['side'], r['distribution'], r['backend'], r['iteration']): float(r['host_total_ms'])
               for r in split_calls if r['build'] in CUDA_SPLIT_STEPPED and r['backend'] != 'cpu_optimized_2'}
if split_sums.keys() != split_hosts.keys() or any(abs(split_hosts[c] - ns / 1e6) > 0.01 for c, ns in split_sums.items()):
    raise ValueError('The steps of a split probe call do not add up to its host_total_ms')
# Raises unless every block of each probe build printed one valid line of each calibration.
run_cuda_probe.calibration(split_receipt, CUDA_SPLIT_STEPPED)
split_readings = split_receipt['pcie_link_readings']
split_marked = [r['block'] for r in split_readings if r['phase'] == 'during' and r['block'] is not None]
if any(r['phase'] not in probe_phases for r in split_readings) or not (
        split_readings and split_readings[0]['phase'] == 'before' and split_readings[-1]['phase'] == 'after'
        and all(probe_phases.index(a['phase']) <= probe_phases.index(b['phase'])
                for a, b in zip(split_readings, split_readings[1:]))
        and all(r['block'] is None for r in split_readings if r['phase'] != 'during')
        and split_marked == sorted(split_marked)
        and all(type(b) is int and 0 <= b < len(split_blocks) for b in split_marked)):
    raise ValueError('The split link readings do not cover the session from before to after in block order')
split_problem = (report_pinned.link_problem(split_readings, split_link['generation'], split_link['width'])
                 or run_cuda_gen4.watch_problem(split_receipt.get('pcie_link_watch_errors', []), split_readings,
                                                split_receipt.get('pcie_link_unread', []),
                                                split_link['generation'], split_link['width']))
if split_problem:
    raise ValueError(split_problem)
print(f'{len(split_blocks)} split probe blocks with {len(split_calls)} calls and {len(split_steps)} steps, the step sums, '
      f'the calibration of every probe block, the receipt and its {len(split_readings)} link readings, the protocol '
      'and forecast commit before the session, and the unchanged protocol and forecast passed')

# The results page of the split session and its check table are made by tools/report_cuda_split.py
# from the files checked above, so either file changing without them, or them without it, fails here.
spec = importlib.util.spec_from_file_location('report_cuda_split', Path(__file__).resolve().parent / 'report_cuda_split.py')
report_cuda_split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_cuda_split)
split_page, split_table = report_cuda_split.outputs(root.parents[1])
if (root.parent / 'cuda-split-results.md').read_text(encoding='utf-8') != split_page:
    raise ValueError('The split results page differs from the split session and its forecast')
if (root / 'cuda-split-forecast-check.csv').read_text(encoding='utf-8') != split_table:
    raise ValueError('The split check table differs from the split session and its forecast')
for value in (split_receipt['source'], split_receipt['protocol_commit']):
    if value not in split_page:
        raise ValueError(f'The split results page does not cite {value}')
spec = importlib.util.spec_from_file_location('render_split_figure', Path(__file__).resolve().parent / 'render_split_figure.py')
render_split_figure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_split_figure)
render_split_figure.check_outputs(root.parents[1])
# The README cites the split page in two sentences, each made from the same values as the page.
for sentence in report_cuda_split.readme_sentences(report_cuda_split.analyse(report_cuda_split.load(root.parents[1]))):
    if sentence not in readme:
        raise ValueError(f'The README does not say what the split page shows: {sentence}')
print('192 split predictions beside their measurements: the page, the check table, the page citations, the figure '
      'and the README sentences passed')

# The range check session under docs/range-check-protocol.json: eight blocks that time check finite
# and the range check in two builds that differ by one header alone. The hashes of the samples and of
# the receipt are pinned here with LF line ends as git keeps them. tools/report_range_check.py refuses
# a protocol, a forecast or samples the receipt does not vouch for, a block that did not pass, a header
# the protocol does not name and a row out of the plan, and it makes the results page and the check
# table. The page says what the function does now and that both builds shared one benchmark, so the header
# and the benchmark of this tree must still be the ones the session timed.
RANGE_CHECK_SHA256 = {'range-check.csv': '5d0dd749624343414084d7b4d1e24f26790dfffeffb67d48b90f2a7640a8e386',
                      'range-check-execution.json': 'fc91dd539191900b1df555133d2451f648691576f0c7fc2a2d83daf833b163b3'}
for name, expected in RANGE_CHECK_SHA256.items():
    if hashlib.sha256((root / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
        raise ValueError(f'Retained evidence changed: {name}')
spec = importlib.util.spec_from_file_location('report_range_check', Path(__file__).resolve().parent / 'report_range_check.py')
report_range_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_range_check)
range_check = report_range_check.load(root.parents[1])
range_receipt = range_check['receipt']
for path, blob in ((report_range_check.run_range_check.HEADER, range_receipt['builds']['after']['header_blob']),
                   (report_range_check.run_range_check.BENCHMARK, range_receipt['benchmark_blob'])):
    data = (root.parents[1] / path).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() != blob:
        raise ValueError(f'{path} is no longer the one the range check session timed')
range_page, range_table = report_range_check.outputs(root.parents[1])
if (root.parent / 'range-check-results.md').read_text(encoding='utf-8') != range_page:
    raise ValueError('The range check results page differs from the session and its forecast')
if (root / 'range-check-forecast-check.csv').read_text(encoding='utf-8') != range_table:
    raise ValueError('The range check table differs from the session and its forecast')
print(f"{len(range_receipt['blocks'])} range check blocks with {len(range_check['rows'])} rows and 24 predictions beside "
      'their measurements: the hashes, the receipt, the timed header and benchmark, the page and the check table passed')

# The finite check session under docs/finite-check-protocol.json: eight blocks that time check finite in
# two builds that differ by one header alone, with the range check after it. The hashes of the samples and
# of the receipt are pinned here with LF line ends as git keeps them. tools/report_finite_check.py refuses a
# protocol, a forecast or samples the receipt does not vouch for, a block that did not pass, a program that
# timed the other check and a row out of the plan, and it makes the results page and the check table. The
# page says what the check does now and that all three paths call it, so the header and the benchmark must
# still be the ones the session timed. Each path must call it for both inputs and may not name isfinite.
FINITE_CHECK_SHA256 = {'finite-check.csv': 'd4ce33ab70d8fb920b52dfa6265b48f2f32122ed09a605678eda164404468c2a',
                       'finite-check-execution.json': '13ea945ba8bfc36b4f66db62857e4dc2d5e364af2a93cfcb1398ad8d9eefaff1'}
for name, expected in FINITE_CHECK_SHA256.items():
    if hashlib.sha256((root / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
        raise ValueError(f'Retained evidence changed: {name}')
spec = importlib.util.spec_from_file_location('report_finite_check', Path(__file__).resolve().parent / 'report_finite_check.py')
report_finite_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_finite_check)
finite_check = report_finite_check.load(root.parents[1])
finite_receipt = finite_check['receipt']
for path, blob in ((report_finite_check.run_finite_check.HEADER, finite_receipt['builds']['after']['header_blob']),
                   (report_finite_check.run_finite_check.BENCHMARK, finite_receipt['benchmark_blob'])):
    data = (root.parents[1] / path).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() != blob:
        raise ValueError(f'{path} is no longer the one the finite check session timed')
for path in ('src/kernels.cpp', 'src/cuda.cu', 'src/sycl.cpp'):
    source = re.sub(r'//[^\n]*|/\*.*?\*/', '', (root.parents[1] / path).read_text(encoding='utf-8'), flags=re.S)
    if [source.count(f'detail::finite({name});') for name in ('values', 'image')] != [1, 1] or 'isfinite' in source:
        raise ValueError(f'{path} no longer checks its input through detail::finite alone, which the finite check page says')
finite_page, finite_table = report_finite_check.outputs(root.parents[1])
if (root.parents[1] / report_finite_check.PAGE).read_text(encoding='utf-8') != finite_page:
    raise ValueError('The finite check results page differs from the session and its forecast')
if (root.parents[1] / report_finite_check.TABLE).read_text(encoding='utf-8') != finite_table:
    raise ValueError('The finite check table differs from the session and its forecast')
print(f"{len(finite_receipt['blocks'])} finite check blocks with {len(finite_check['rows'])} rows and 12 predictions beside "
      'their measurements: the hashes, the receipt, the timed header and benchmark, the call sites, the page and the check '
      'table passed')

# The complete call session under docs/complete-call-protocol.json: 32 blocks that time every complete call
# and then the host checks alone, in a build from before both faster checks and a build of main with them.
# The hashes of the samples, the link readings and the receipt are pinned here with LF line ends as git keeps
# them. tools/report_complete_call.py has the rules and was committed with the protocol before the first
# sample. It refuses files the receipt does not vouch for, a block that did not pass, a row out of the plan and
# a link that does not qualify. The rules, the runner, the protocol, the forecast and its script must still have
# the git ids the receipt records. tools/write_complete_call_page.py makes the page and the check table.
COMPLETE_CALL_SHA256 = {'complete-call-calls.csv': '0a15fa6d4e27d318dd1bb163a7d3c38a97c21550ef5748eb15f1bc655359cd84',
                        'complete-call-checks.csv': 'f7c078075ccb8e34607003405d4b8122944d121da9a8161f538c0eb8b8046027',
                        'complete-call-link.csv': 'd1c50f40a6f231cf2931b78cc3c032bfcad0b7321d4ba81f22f49ac49738fb13',
                        'complete-call-execution.json': '521a6ab7af89227cce2dc7536d3e19248dfecb5c719d37ad666783a81f86f5dc'}
for name, expected in COMPLETE_CALL_SHA256.items():
    if hashlib.sha256((root / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
        raise ValueError(f'Retained evidence changed: {name}')
spec = importlib.util.spec_from_file_location('write_complete_call_page', Path(__file__).resolve().parent / 'write_complete_call_page.py')
complete_call = importlib.util.module_from_spec(spec)
spec.loader.exec_module(complete_call)
complete_page, complete_table = complete_call.outputs(root.parents[1])
if (root.parents[1] / complete_call.PAGE).read_text(encoding='utf-8') != complete_page:
    raise ValueError('The complete call results page differs from the session and its forecast')
if (root.parents[1] / complete_call.TABLE).read_text(encoding='utf-8') != complete_table:
    raise ValueError('The complete call check table differs from the session and its forecast')
complete_session = complete_call.report.load(root.parents[1])
print(f"{len(complete_session['receipt']['blocks'])} complete call blocks with {len(complete_session['calls'])} calls, "
      f"{len(complete_session['checks'])} host checks and {len(complete_session['link'])} link readings, and 60 predictions beside "
      'their measurements: the hashes, the receipt, the rules, the page and the check table passed')

# The compiler session under docs/host-check-compilers-protocol.json: 48 blocks that time both host checks in
# builds of GCC, Clang and MSVC, from before and after each change. The hashes of the samples and the receipt are
# pinned here with LF line ends as git keeps them. tools/report_host_check_compilers.py has the rules and was
# committed with the protocol before the first sample. It refuses files the receipt does not vouch for, a block
# that did not pass and a row out of the plan, and the protocol, the runner and the rules must still have the git
# ids the receipt records. tools/write_host_check_compilers_page.py makes the page.
COMPILERS_SHA256 = {'host-check-compilers.csv': 'c9c106c6709f0bd5df3a358150d79dbacfd79a9a2a72b05a6404a40d119981fe',
                    'host-check-compilers-execution.json': 'a55f0d977143652b1fae8c81008067caf1b1a8222fa588d523d8940b028a81c0'}
for name, expected in COMPILERS_SHA256.items():
    if hashlib.sha256((root / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
        raise ValueError(f'Retained evidence changed: {name}')
spec = importlib.util.spec_from_file_location('write_host_check_compilers_page',
                                              Path(__file__).resolve().parent / 'write_host_check_compilers_page.py')
compilers_page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compilers_page)
compilers_session = compilers_page.report.load(root.parents[1])
if (root.parents[1] / compilers_page.PAGE).read_text(encoding='utf-8') != compilers_page.output(root.parents[1]):
    raise ValueError('The compiler results page differs from its session')
print(f"{len(compilers_session['receipt']['blocks'])} blocks of the host checks with three compilers and {len(compilers_session['rows'])} "
      'rows: the hashes, the receipt, the rules and the page passed')
