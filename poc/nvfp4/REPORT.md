# NVFP4 transformer weights for kiyo-ltx: results on Windows

Measured on 2026-12-20.

## Summary

- The NVFP4 matrix product and the conversion work with the Python of the Windows build.
- A full restore takes 10% less time than int8, and 15% less when both use comfy-kitchen's other kernels. Two int8 runs differed by 1 second (0.3%).
- About half of the seconds saved are startup. Per frame, NVFP4 saves 6.5%, or 11% with kitchen. Long videos should end up closer to that.
- Peak RAM drops by 4 to 5 GiB. Peak GPU memory does not change.
- By eye, the quality is well within the acceptable range. Fine detail is slightly less crisp than int8, but the picture looks more natural.

"kitchen" below means comfy-kitchen's int8 attention and fp16 conv3d, which v0.19.3 uses when comfy-kitchen is installed.
The runs without it set `KUKKIRI_LTX_KITCHEN=0`.

## Setup

| Item | Value |
| --- | --- |
| GPU | GeForce RTX 5060 Ti 16 GB (driver 621.40) |
| CPU / RAM | Ryzen 7 5700X / 64 GB |
| OS | Windows 11 Enterprise |
| kukkiri | v0.19.3 with this branch's change to `ltx.py` |
| Model | kiyo-ltx-v1.2, detector v2 |
| torch / comfy-kitchen | 2.14.0+cu130 / 0.2.42 |
| Input | one 105-second 1080p clip at 59.94 fps (3,121 output frames) |

The Linux figures are from an RTX 5080 with kukkiri v0.14.3 and kiyo-ltx-v1.
Both versions differ from this test, so only the ratios are comparable.

## Matrix product (`smoke`)

Four runs gave nearly the same values.
The relative error against the product of the dequantized values was 0.0017 for every shape.

| Shape | NVFP4 | int8 | Speedup |
| --- | ---: | ---: | ---: |
| 4096 -> 4096 | 0.67 to 0.72 ms | 1.30 to 1.34 ms | 1.87x to 1.95x |
| 4096 -> 16384 | 2.80 to 2.82 ms | 5.53 to 5.56 ms | 1.96x to 1.98x |
| 16384 -> 4096 | 4.54 to 4.58 ms | 5.22 to 5.24 ms | 1.14x to 1.15x |

Only 16384 -> 4096, the shape of `ff.net.2`, falls short of the 1.8x to 1.9x seen on the RTX 5080.
The cause was not investigated.

## Conversion (`convert`)

The conversion took 19 seconds.
It put 384 layers in NVFP4 and merged the LoRA into 480 layers.
The file is 8,422,978,496 bytes, down from 13,364,075,432.
The relative weight error is 0.0941 on average (0.0915 to 0.0954).

## Single clips (`clips`, `compare`)

Times are the median of six 96-frame clips, compiled, with 0 resident blocks.
PSNR, mean absolute difference and gain compare all eight saved clips with the first int8 run.

| Configuration | Time | vs int8 | Linux, vs int8 | Y PSNR | Mean abs. diff. | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| int8 | 7.187 s | - | - | - | - | - |
| int8, second run | 7.205 s | +0.3% | - | 47.67 to 50.07 dB | 0.611 | 0.9997 to 1.0003 |
| NVFP4 | 6.648 s | -7.5% | -12% | 39.86 to 40.94 dB | 1.772 | 0.9897 to 0.9950 |
| int8 + kitchen | 5.595 s | -22.2% | -21% | 47.30 to 49.84 dB | 0.653 | 0.9995 to 1.0003 |
| NVFP4 + kitchen | 4.928 s | -31.4% | -33% | 39.76 to 40.88 dB | 1.783 | 0.9914 to 0.9948 |

With kitchen in both, NVFP4 takes 11.9% less time.

Two int8 runs of this test differ by about 48 dB, while two full int8 restores (below) are identical.
The variation therefore comes from restoring the clips on their own. Its cause was not investigated.

## Full restore (`restore`)

One run per configuration, two for int8.
All five ran in one pass with 0 resident blocks and restored 2,875 frames.
Memory is the peak minus the usage before the start.

| Configuration | Restore time | vs int8 | Linux, vs int8 | Startup | Per frame | RAM | GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| int8 | 286 s | - | - | 71.9 s | 68.6 ms | 16.0 GiB | 9.5 GiB |
| NVFP4 | 257 s | -10.1% | -10% | 56.8 s | 64.2 ms | 11.8 GiB | 9.5 GiB |
| int8 + kitchen | 238 s | -16.8% | -17% | 66.1 s | 55.2 ms | 16.1 GiB | 9.3 GiB |
| NVFP4 + kitchen | 202 s | -29.4% | -29% | 48.6 s | 49.2 ms | 11.6 GiB | 9.3 GiB |
| int8, second run | 287 s | +0.3% | - | 71.1 s | 69.2 ms | 16.5 GiB | 9.7 GiB |

"Startup" and "Per frame" are the values kukkiri records in `speeds.json` for its time estimates.

About 15 of the 29 seconds saved by NVFP4 are startup, and about 18 of the 36 seconds with kitchen.
The converted file already has the LoRA merged and is smaller, so there is nothing to merge at startup and less to read.
The two effects were not measured separately.
int8 weights with the LoRA merged ahead of time might start faster too.

The savings per frame (6.5%, and 11.0% with kitchen in both) are close to those of the single clips (7.5% and 11.9%).

### Difference between the finished videos

These values cover the whole frame, including the areas that were not restored.

| Pair | Y PSNR, whole video | Lowest frame, all planes |
| --- | ---: | ---: |
| int8, first and second run | identical | - |
| NVFP4 and int8 | 46.50 dB | 41.21 dB |
| int8 + kitchen and int8 | 47.43 dB | 42.29 dB |
| NVFP4 + kitchen and int8 + kitchen | 46.39 dB | 41.24 dB |

The single clips were 0.5 to 1.0% darker with NVFP4.
The finished videos do not show this in the average: the mean Y of the whole frame is 160.550 to 160.555 in all of them.

## Visual check

One person compared two pairs of finished videos: NVFP4 with int8, and NVFP4 + kitchen with int8 + kitchen.

- The quality is well within the acceptable range.
- With or without kitchen, fine detail is slightly less crisp than with int8.
- NVFP4 looks more natural and less artificial.
- This is a personal impression, and the difference is a matter of taste.

## Limits

- One video, one viewer, and one full run per configuration except int8.
- The measurements used the same change to `ltx.py` with an earlier copy of the tools, whose messages were not in English and which set the import paths differently. With the tools in this branch, `smoke`, `convert`, `clips` and `compare` were run again, and `convert` produced an identical file. `restore` and `capture` were not run again.
