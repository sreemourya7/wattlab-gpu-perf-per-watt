# wattlab

Measure GPU performance per watt, and check how far the GPU's own power sensor can be trusted.

Status: Part 5 of 6 (sampler + benchmark runner + workloads + wall-meter comparison + report). The full README arrives with the final part.

## Setup (Windows PowerShell)

Use a virtual environment where the CUDA build of PyTorch already works, or make a new one:

```powershell
cd wattlab
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install numpy transformers matplotlib      # plus the CUDA build of PyTorch, from pytorch.org
```

## Try it without a GPU

```powershell
pytest                                        # 95 checks
wattlab suite --sim workloads\smoke --out results\try       # three CPU workloads, simulated power sensor
wattlab fake-meter results\try --out results\try-meter.csv  # an invented wall-meter log
wattlab compare results\try --meter-csv results\try-meter.csv
wattlab report results\try                                  # writes results\try\report.md and charts
```

## Run on the GPU

```powershell
wattlab sample --seconds 10                               # does this GPU report power?
wattlab run --config workloads\matmul-cublas.toml         # one workload
wattlab suite workloads                                   # every workload in the folder
```

## Check against a wall meter

Plug the computer into a logging power meter, start the meter's log, run the suite, then:

```powershell
wattlab compare results\suite-<time> --meter-csv meter.csv --adapter-efficiency 0.88
```

The meter's clock does not need to match the PC's; the offset is worked out from the data.
For a meter that cannot log, read its display by hand:

```powershell
wattlab compare results\suite-<time>\matmul-cublas --manual-idle 47 --manual-busy 178
```

If the GPU cannot report its own power, add `--no-sensor` to `run` or `suite`. The benchmark
then records timing only, and `compare` supplies all the power numbers from the meter.

## Write the report

```powershell
wattlab report results\suite-<time>
```

This writes `report.md` and a `charts` folder inside the results folder: test system, findings,
results table, head-to-head comparisons, the wall-meter check, and every caveat the tool raised.
It only reads saved files, so it can be run again at any time.

## Bundled workloads

| Config | Domain | What it runs | Metric |
|---|---|---|---|
| `matmul-cublas.toml` | AI kernel | FP32 4096x4096 matrix multiply through PyTorch (cuBLAS) | GFLOPS |
| `llm-gpt2.toml` | AI inference | GPT-2 small text generation, KV cache on | tokens/s |
| `llm-gpt2-nocache.toml` | AI inference | The same with the KV cache off | tokens/s |
| `blender-cycles.toml` | Professional visualization | Cycles GPU render of a built-in scene (needs Blender) | megasamples |
| `sgemm-custom.toml.example` | AI kernel | Template for a hand-written SGEMM kernel | GFLOPS |

## How a workload talks to wattlab

A workload is any program that prints its score, and optionally two marker lines
around the part worth measuring:

```
WATTLAB_BEGIN        <- measurement starts here
...the timed work...
WATTLAB_END          <- and stops here
GFLOPS: 812.4
```

The workload must flush its output after each marker so the line arrives on time.
A small TOML file tells wattlab how to launch it and how to find the score; see `workloads/`.
