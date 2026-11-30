# wattlab

Measure GPU performance per watt, and check how far the GPU's own power sensor can be trusted.

Status: Part 2 of 6 (power sampler + benchmark runner). The full README arrives with the final part.

## Setup (Windows PowerShell)

```powershell
cd wattlab
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Try it

```powershell
pytest                                             # 28 checks, no GPU needed

# Part 1: the sampler
wattlab sample --sim --seconds 8                   # simulated sensor
wattlab sample --seconds 10 --out idle.trace.csv   # real GPU
wattlab probe                                      # how often the sensor refreshes (run while the GPU is busy)

# Part 2: a full benchmark (idle baseline, 1 warm-up, 5 measured runs)
wattlab run --sim --name demo --metric-name mops -- python examples\fake_workload.py
```

## How a workload talks to wattlab

A workload is any program that prints its score, and optionally two marker lines
around the part worth measuring:

```
WATTLAB_BEGIN        <- measurement starts here
...the timed work...
WATTLAB_END          <- and stops here
score: 812.4
```

The workload must flush its output after each marker so the line arrives on time.
