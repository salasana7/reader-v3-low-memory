# Lower-memory V3 ink detection

This code uses less memory to run Reader V3, an ink detector for X-ray scans of the Herculaneum scrolls. Domenico Russo developed Reader V3, and Jeff and David Chen adapted it for their prize-winning work on scroll PHerc. 846A. [Original model](https://github.com/DomRusso2/reader-v3) · [Prize announcement](https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up)

On an Apple Silicon Mac, our implementation ran Jeff and David Chen’s version with **71.1% less peak CPU memory** (5.89 GB down to 1.70 GB) using the same weights and patch size. Every ink score matched the original implementation bit for bit on six test patches and two complete scan strips. [All six-patch measurements and hashes](evidence/row-tiled-repeats.json) · [Complete-strip comparisons](evidence/row-tiled-full-maps.json) · [Frozen experiment design](evidence/row-tile-protocol.md)

| Implementation | Median peak process RAM | Median time for six forward passes |
|---|---:|---:|
| Original V3 | 5.89 GB | 3.95 s |
| Two-plane tiles | 2.08 GB | 3.38 s |
| Two-plane, 64-row tiles | 1.70 GB | 3.61 s |

Each process loaded the same full-precision checkpoint, used four PyTorch CPU threads and processed the same six different 17×384×384 inputs. We rotated the execution order across three rounds. GB means one billion bytes. The six patches comprised a public PHerc. 139 region and five established fragment regions. The two additional full-strip evaluations on PHerc. 1667 and PHerc. 51 compared all float32 pixels, including all 841,798 eligible pixels. The patch and strip evaluations overlap. Combining their counts would double-count some pixels. Timings describe this one system. GPU performance and stroke discovery require separate evidence.

## Reuse on other scrolls

The same code also runs Domenico Russo's original public Reader V3. Brian Koenders used that checkpoint on PHerc. 846B, where the Challenge papyrologists identified 15 letters. The Chens used their own fine-tuned V3 as one component of their PHerc. 846A ensemble. The memory measurements here cover the V3 component during CPU inference. [Koenders' checkpoint and inference code](https://github.com/brkzak/Pherc0846B_submission/blob/main/infer_letters.py) · [Challenge team's account](https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up)

We reran the three-mode benchmark with Russo's public weights on one 384 × 384 crop each from PHerc. 139 and PHerc. 841. Russo reports withholding the entire PHerc. 841 scroll from training. On each crop the median peak fell from 5.21 GB to 1.70 GB (67.4%) and every output score matched bit for bit across nine fresh CPU processes. These single-patch measurements use a different workload from the six-patch Chens benchmark above. To reproduce them, pass Russo's `reader-v3.pth` to `benchmark_roi.py` with the same PHerc. 139 coordinates below or the PHerc. 841 source and coordinates in the manifest. [Public weights and checksum](https://huggingface.co/domenicor046/reader-v3/blob/main/reader-v3.pth) · [Training and evaluation](https://github.com/DomRusso2/reader-v3) · [PHerc. 841 input](evidence/russo-841-input.json) · [PHerc. 841 runs](evidence/russo-v3-pherc841.json) · [PHerc. 139 runs](evidence/russo-v3-pherc139.json)

## Use with an existing model

~~~python
from slab import use_depth_slabs

reader = use_depth_slabs(reader.eval(), planes=2, rows=64)
~~~

Two depth convolutions load each tile with the neighboring rows and depth planes of its actual input. Only the physical patch boundaries receive zero padding. The remaining layers, including normalization and attention, use the original full-patch computation. Passing only planes=2 uses the earlier depth-only implementation.

## Reproduce a public Zarr comparison

Use the Vesuvius ink-model environment with Python, PyTorch, NumPy, Zarr and requests. The tested system used PyTorch 2.11.0, Zarr 3.4.2 and Villa revision 17502fdecc41d2575fd709312516b7c0d146a710. Obtain the Chens' submitted full-precision ckpt_001000.pth, SHA-256 5d38ad83f373f7ddd299ac461e15e0c09e794900b56f9274e26eba1232808705, run mix28_ps5_s1 at step 999. Their later public training recipe uses a different run name. To use a source checkout without installing Villa, add the option --villa-source /path/to/villa/vesuvius/src/vesuvius after installing upstream model dependencies. [Submitted checkpoint folder](https://drive.google.com/drive/folders/1TTrmyW-UHnj-MG_rCYiJJMpXL3NPc6Qg) · [Chens' repository](https://github.com/jeff-j-chen/HercUeNet) · [Matching Villa revision](https://github.com/ScrollPrize/villa/tree/17502fdecc41d2575fd709312516b7c0d146a710/vesuvius) · [Official tutorial](https://scrollprize.org/open_problems/ink_detection)

~~~sh
python fetch_example.py pherc139.zarr
python run_roi.py ckpt_001000.pth pherc139.zarr/0 stock.npy --origin 6 2944 3968 --planes 0
python run_roi.py ckpt_001000.pth pherc139.zarr/0 rows.npy --origin 6 2944 3968 --planes 2 --rows 64
python compare.py stock.npy rows.npy
~~~

The fetcher downloads the nine public chunks required for this patch into a sparse Zarr. Use this copy only at the specified coordinates. On the tested CPU all 147,456 float32 values matched. The expected SHA-256 of raw output bytes is c40454544a5615c58da0a008cffa03451ef1a78825bff97879a053670ce0ee83. Kernel choice can differ on other architectures and versions. Run both implementations on the same system. [Input provenance](evidence/source-roi.json) · [Nine runs from the extracted package](evidence/pherc139-nine-run-check.json)

For a repeatable fresh-process memory comparison on this one public patch, run the following command. The recorded six-patch benchmark above used six forward passes per process, so the absolute timings and peaks of this one-patch example may differ.

~~~sh
python benchmark_roi.py ckpt_001000.pth pherc139.zarr/0 --origin 6 2944 3968 --output measurements.json
~~~

The earlier two-plane experiment on five patches run twice measured 5.94 GB for stock and 2.14 GB for depth-only. The separate organizers' seed-42 model at its own input size also produced identical maps with the depth-only change. Exact tiling has prior art. Our implementation applies the principle inside the released V3 architecture and measures the resulting process memory and score fidelity on scroll CT. [Earlier V3 runs](evidence/ram-repeats.json) · [Other detector, depth-only](evidence/official-stock-slab-audit.json) · [Published exact tiling precedent](https://pmc.ncbi.nlm.nih.gov/articles/PMC10914126/)
