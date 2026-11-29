# wattlab

Measure GPU performance per watt, and check how far the GPU's own power sensor can be trusted.

Status: Part 1 of 6 (power sampler). The full README arrives with the final part.

## Setup (Windows PowerShell)

```powershell
cd wattlab
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Try it

```powershell
pytest                                             # 11 checks, no GPU needed
wattlab sample --sim --seconds 8                   # simulated sensor
wattlab sample --seconds 10 --out idle.trace.csv   # real GPU
wattlab probe                                      # how often the sensor refreshes (run while the GPU is busy)
```
