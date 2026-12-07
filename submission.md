# Reader V3 with 71% less peak CPU memory

We changed how Reader V3 processes scroll scans so the full ink detector can run on CPUs with less RAM. On an Apple Silicon Mac, peak memory for Jeff and David Chen’s version fell from 5.89 GB to 1.70 GB. Every ink score matched on six test patches and on two complete strips from PHerc. 1667 and 51. Domenico Russo’s original model used 67% less peak memory on patches from PHerc. 139 and 841, also with identical scores. [Code and benchmarks](README.md) · [Villa pull request](https://github.com/ScrollPrize/villa/pull/2910)
