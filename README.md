# wattlab

Measure GPU performance per watt, and check how far the GPU's own power sensor can be trusted.

A GPU is limited by the power it can draw and the heat it can shed, so the number that
matters is not speed alone but **work done per joule**. wattlab answers two questions:

1. **How efficient is this workload on this GPU?** It runs real workloads (a matrix-multiply
   kernel, LLM text generation, a Blender render), records GPU power while they run, and
   reports performance per watt with the run-to-run spread.
2. **Can the power number be trusted?** That number comes from the GPU's own on-board
   sensor. wattlab compares it with a physical power meter at the wall socket and reports
   how much of the rise seen at the wall the sensor accounts for.

It is a command-line tool written in Python. Everything can be tried without a GPU by using
the built-in simulated sensor.

## How it works

```mermaid
flowchart LR
    C["Workload config (TOML)"] --> R["Runner: idle baseline, warm-up, repeats"]
    S["GPU power sensor (NVML)"] -- samples --> R
    R -- launches --> W["Workload: matmul, LLM, render"]
    R --> D[("Results: JSON + raw power traces")]
    M["Wall meter log (CSV)"] --> X["Compare: align clocks, rise against rise"]
    D --> X
    X --> D
    D --> P["Report: tables, charts, findings"]
```

| Stage | What happens |
|---|---|
| Sample | A background thread reads GPU power several times a second and adds the readings up into joules. |
| Run | Each workload gets an idle baseline, a discarded warm-up, and repeated measured runs. Only the section the workload marks as its timed work is measured. |
| Compare | A wall meter's log is lined up with the PC's clock automatically, and the rise from idle to busy is compared on both. |
| Report | One Markdown page with the test system, findings, tables, four charts and every caveat the tool raised. |

## Quick start (no GPU needed)

Requires Python 3.11 or newer.

```powershell
git clone <this repository>
cd wattlab
python -m venv .venv
.venv\Scripts\Activate.ps1            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

pytest                                                        # the test suite
wattlab suite --sim workloads\smoke --out results\try         # three CPU workloads, simulated sensor
wattlab fake-meter results\try --out results\try-meter.csv    # an invented wall-meter log
wattlab compare results\try --meter-csv results\try-meter.csv
wattlab report results\try                                    # writes results\try\report.md
```

The LLM smoke workloads need PyTorch and `transformers`; without them those two are
reported as failed and the rest of the suite carries on.

An example of the finished report, made this way, is in
[`docs/example-simulated/report.md`](docs/example-simulated/report.md).
**Its numbers come from the simulator. They are not measurements of any hardware.**

## Measuring a real GPU

```powershell
pip install numpy transformers matplotlib     # plus the CUDA build of PyTorch, from pytorch.org
wattlab doctor                                # can this GPU report power? which workloads can run?
wattlab suite workloads                       # run every bundled workload
wattlab compare results\suite-<time> --meter-csv meter.csv     # optional: check against a wall meter
wattlab report results\suite-<time>
```

The step-by-step procedure, including how to prepare the machine and what to do when a GPU
cannot report its own power, is in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Commands

| Command | Purpose |
|---|---|
| `wattlab doctor` | Check the machine: GPU, power sensor, libraries the workloads need. |
| `wattlab sample` | Record GPU power for a fixed time and print mean, peak and energy. |
| `wattlab probe` | Measure how often the sensor's reading actually refreshes. |
| `wattlab run` | Benchmark one workload, from a config file or any command. |
| `wattlab suite` | Benchmark every config in a folder into one results folder. |
| `wattlab compare` | Compare saved results with a wall meter log, or with hand-read values. |
| `wattlab report` | Write `report.md` and charts for saved results. |
| `wattlab fake-meter` | Invent a wall-meter log for saved results, to try `compare` without a meter. |

`--sim` swaps in a simulated sensor. `--no-sensor` records timing only, for a GPU that cannot
report power; `compare` then supplies all power figures from the wall meter.

## Bundled workloads

| Config | Domain | What it runs | Metric |
|---|---|---|---|
| `matmul-cublas.toml` | AI kernel | FP32 4096×4096 matrix multiply through PyTorch (cuBLAS underneath) | GFLOPS |
| `llm-gpt2.toml` | AI inference | GPT-2 small text generation, KV cache on | tokens/s |
| `llm-gpt2-nocache.toml` | AI inference | The same with the KV cache off | tokens/s |
| `blender-cycles.toml` | Professional visualization | Cycles GPU render of a scene the script builds itself (needs Blender) | megasamples |
| `sgemm-custom.toml.example` | AI kernel | Template for a hand-written SGEMM kernel, sized to match `matmul-cublas` | GFLOPS |

Workloads that share a metric are ranked against each other in the report, so the two LLM
configs show what the KV cache is worth in tokens per joule, and a custom kernel can be set
directly against cuBLAS.

## Adding a workload

A workload is any program, in any language, that prints its score. Two optional marker lines
tell wattlab which part to measure:

```
WATTLAB_BEGIN        <- measurement starts here
...the timed work, ideally 30 seconds or more...
WATTLAB_END          <- and stops here
GFLOPS: 812.4
```

Flush the output after each marker so the line arrives on time. Then describe it in a small
TOML file:

```toml
name = "my-kernel"
description = "Hand-written FP32 SGEMM, 4096x4096"
domain = "AI kernel"
command = ["C:\\path\\to\\sgemm.exe", "4096", "30"]
metric_name = "gflops"
metric_regex = 'GFLOPS:\s*([0-9.eE+-]+)'
metric_kind = "rate"          # "rate" = units per second, "count" = total units of work
```

## Method in brief

- **Energy** is the area under the power-against-time curve (trapezoid rule).
- **Efficiency** is work divided by energy. For a speed metric that equals speed divided by
  average power, the usual "performance per watt".
- **Overall** efficiency counts all the power the GPU drew. **Above idle** counts only what
  the workload added to the idle baseline. Both are reported.
- **Repeats** give a mean and a coefficient of variation; one warm-up run is discarded.
- **Wall-meter check:** the meter and the GPU sensor measure different things (whole machine
  plus adapter loss against the card alone), so only the *rise* from idle to busy is compared,
  with a short guard left out at each end of every section.

The full method, with the reasoning behind each choice, is in [`docs/METHOD.md`](docs/METHOD.md).

## Validation

Before trusting the pipeline on hardware, it is checked against a simulated machine whose true
values are known. In one such check (20-second runs, a meter logging once a second with 0.5 W
of noise, its clock set 7.5 s away from the PC's):

| Quantity | True value | Recovered |
|---|---|---|
| Clock offset between meter and PC | 7.5 s | 7.0 s |
| Wall power at idle | 47.05 W | 47.19 W |
| Wall power while busy | 180.00 W | 180.00 W |
| GPU sensor's share of the rise at the wall | 79.0% | 79.1% |

The clock offset is found to within about half a meter interval; the guard band at each end of
a section absorbs what is left. In a second check, three workloads at 60, 90 and 120 W were
fitted with a line, and the slope came out at 1.14 wall watts per sensor watt, the value
expected from the simulated adapter's 88% efficiency (1 ÷ 0.88).

```powershell
wattlab run --sim --name check --metric-name mops --repeats 2 --warmup 0 --idle-seconds 10 --cooldown 5 --out results\check -- python examples\fake_workload.py --load-seconds 1 --work-seconds 20
wattlab fake-meter results\check --out results\check-meter.csv --clock-offset 7.5 --interval 1
wattlab compare results\check --meter-csv results\check-meter.csv --adapter-efficiency 0.88
```

The test suite repeats checks of this kind on every run, along with the error paths: a crashed
or hung workload, an unreadable meter log, a log that does not cover the benchmark, and a
repeating benchmark whose clock alignment is ambiguous.

## Limits

- A wall meter sees the whole machine and the power adapter's losses. It **bounds** the GPU
  sensor; it does not prove it exact. Isolating the card needs measurement on its own supply rails.
- The sensor refreshes on its own schedule (`wattlab probe` measures it). Sampling faster than
  that adds nothing, and very short runs are dominated by their edges. The tool warns when a
  measured section holds too few readings.
- On a laptop, battery charging and screen brightness change wall power. The runbook says how
  to hold them steady.
- The Blender workload and the GPU paths of the PyTorch workloads depend on software versions
  on the test machine; `wattlab doctor` reports what is usable.

## Results

Measured results are published in [`results/published/`](results/published/) as a generated
`report.md` with its charts and raw data. Anything produced with `--sim` or `fake-meter`
carries a "Simulated data" banner and is kept out of that folder.

## Project layout

```
src/wattlab/
    sensors.py     where a watt reading comes from: NVML, simulated, or none
    sampler.py     background sampling, power traces, joules
    workload.py    what a workload is and how its score is found
    runner.py      idle baseline, warm-up, repeats, efficiency, warnings
    config.py      workload config files (TOML)
    suite.py       several workloads into one results folder
    meter.py       wall-meter logs, clock alignment, sensor-against-wall comparison
    report.py      Markdown report, charts, findings
    doctor.py      machine check
    cli.py         the command line
workloads/         bundled workloads and their configs
examples/          a stand-in workload used by the tests
tests/             the test suite
docs/              method, runbook, design notes, example report
```

## What this project covers

- **Power and energy measurement:** sampling a sensor, integrating to joules, idle baselines,
  net against gross figures, and where the error comes from at the edges of a measurement.
- **Benchmark methodology:** warm-up, repeats, spread, cooldown, fixed work per run, and
  recording the test system with every result.
- **Cross-checking instruments:** aligning two clocks by correlation, comparing rises rather
  than levels, guard bands, and reading a line fit as watts-at-the-wall per watt-at-the-GPU.
- **GPU workloads across domains:** a GEMM kernel through cuBLAS, autoregressive LLM inference
  with and without the KV cache, and a path-traced render.
- **Test automation in Python:** a config-driven runner, subprocess control with timeouts,
  structured results, generated reports, and a test suite that validates the method against
  known ground truth.

## Tests

```powershell
pytest
```

The suite needs no GPU. It uses the simulated sensor, a stand-in workload and invented meter
logs, and takes about two minutes.
