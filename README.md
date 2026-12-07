# Reader V3 with less CPU memory

Domenico Russo developed Reader V3 to detect ink in X-ray scans of the Herculaneum scrolls. Jeff and David Chen adapted it for scroll PHerc. 846A. On an Apple Silicon Mac, tiling cut peak memory for their version from **5.89 GB to 1.70 GB**. Every ink score matched bit for bit on six patches and two complete scan strips. [Russo’s model](https://github.com/DomRusso2/reader-v3) · [Jeff and David Chen’s adaptation](https://github.com/jeff-j-chen/HercUeNet)

## Use it

Apply the wrapper to a loaded Reader V3 model.

```python
from slab import use_depth_slabs

reader = use_depth_slabs(reader.eval(), planes=2, rows=64)
```

The wrapper splits two 3D convolutions into tiles. Each tile includes the neighboring rows and depth planes needed to compute its edges. The detector uses its original weights, precision and patch size.

## Benchmarks

| Model and workload | Peak RAM, original | Peak RAM, tiled | Reduction |
|---|---:|---:|---:|
| Chen fine-tune, six 17 × 384 × 384 patches | 5.89 GB | 1.70 GB | 71.1% |
| Russo’s original, one patch each from PHerc. 139 and 841, tested separately | 5.21 GB | 1.70 GB | 67.4% |

Each figure is the median of three fresh processes using four CPU threads. The six forward passes took 3.95 seconds before tiling and 3.61 seconds after. The two complete strips from PHerc. 1667 and 51 covered 841,798 eligible pixels. [Six-patch measurements](evidence/row-tiled-repeats.json) · [Strip comparisons](evidence/row-tiled-full-maps.json) · [PHerc. 139](evidence/russo-v3-pherc139.json) · [PHerc. 841](evidence/russo-v3-pherc841.json)

## Reproduce the PHerc. 139 result

Use the Villa ink-detection environment with NumPy and requests. We tested PyTorch 2.11.0 and Zarr 3.4.2. Download the submitted checkpoint `ckpt_001000.pth` from run `mix28_ps5_s1`. [Checkpoint folder](https://drive.google.com/drive/folders/1TTrmyW-UHnj-MG_rCYiJJMpXL3NPc6Qg) · [Tested Villa revision](https://github.com/ScrollPrize/villa/tree/17502fdecc41d2575fd709312516b7c0d146a710/vesuvius) · [Setup guide](https://scrollprize.org/open_problems/ink_detection)

```sh
python fetch_example.py pherc139.zarr
python run_roi.py ckpt_001000.pth pherc139.zarr/0 stock.npy --origin 6 2944 3968 --planes 0
python run_roi.py ckpt_001000.pth pherc139.zarr/0 tiled.npy --origin 6 2944 3968 --planes 2 --rows 64
python compare.py stock.npy tiled.npy
```

The download contains just this patch. On the tested Mac, `compare.py` reported `0 of 147456 float32 predictions differ bit-for-bit.` To measure peak RAM on your machine, run the same patch in fresh processes.

```sh
python benchmark_roi.py ckpt_001000.pth pherc139.zarr/0 --origin 6 2944 3968 --output measurements.json
```
