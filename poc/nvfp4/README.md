# PoC: NVFP4 transformer weights for kiyo-ltx

A proof of concept on top of v0.19.3, not meant to be merged as it is.
384 of the transformer's 576 int8 layers (8 per block, 48 blocks) are stored and computed in NVFP4 through comfy-kitchen.
The other 192 layers stay int8.

Without `KUKKIRI_LTX_TRANSFORMER`, kukkiri behaves as before.

## Requirements

- An RTX 50 series GPU
- `comfy-kitchen==0.2.42` (installed with `--no-deps`)
- The kiyo-ltx-v1.2 weights, and 8 GB of disk space for the converted file

## Usage

Run from the repository root, with the Python that has kukkiri's dependencies.
On Windows, set `KUKKIRI_WEIGHTS_ROOT` to the folder that holds the weights.

```
python poc/nvfp4/nvfp4_tool.py smoke
python poc/nvfp4/nvfp4_tool.py convert ltx-v1.2 ltx-v1.2-nvfp4.safetensors
```

Then set `KUKKIRI_LTX_TRANSFORMER` to the converted file and restore:

```
python poc/nvfp4/nvfp4_tool.py restore in.mp4 -o out.mp4 --model kiyo-ltx-v1.2
```

`convert` merges the LoRA before quantizing, so the file only works with the version it was made for, at `--ltx-strength` 1.0.
Any other combination stops with an error.

## Files

| File | Content |
| --- | --- |
| `../../kukkiri/ltx.py` | `Nvfp4Linear` and the `KUKKIRI_LTX_TRANSFORMER` switch |
| `nvfp4_tool.py` | Entry point: `smoke`, `convert`, `restore`, `capture`, `clips`, `compare` |
| `convert_nvfp4.py` | The int8 to NVFP4 conversion |
| `measure.py` | Records time, GPU memory and RAM of a command |
| [`REPORT.md`](REPORT.md) | Full results on Windows |
