from __future__ import annotations

from kukkiri.geometry import CLIP, LEAD, SEAM, seam_weights

SIDE = 32


def _pad(x):
    import torch

    h, w = x.shape[1:3]
    if not (-h % SIDE or -w % SIDE):
        return x
    ys = torch.arange(h + -h % SIDE, device=x.device).clamp_(max=h - 1)
    xs = torch.arange(w + -w % SIDE, device=x.device).clamp_(max=w - 1)
    return x[:, ys[:, None], xs]


def _restore_clip(ltx, clip, lead=None):
    import torch

    h, w = clip[0].shape[:2]
    device = clip[0].device
    x = _pad(torch.stack(clip))
    try:
        out = ltx.restore_canvas(x, None if lead is None else _pad(lead))
    except torch.OutOfMemoryError as e:
        raise MemoryError(f"not enough GPU memory to restore the full frame at {w}x{h}: use a smaller video (or "
                          "--max-1080p above 1080p), or restore without --full-frame") from e
    del x
    return torch.from_numpy(out[:, :h, :w]).to(device).float()


def restore(frames, ltx, sink) -> int:
    import torch

    held, tail, lead = [], None, None
    start = 0

    def emit(clip, last: bool):
        nonlocal tail, lead, start
        sp = list(range(len(clip)))
        w = seam_weights(sp, tail is not None, not last)
        y = _restore_clip(ltx, clip, lead)
        n = len(clip) if last else len(clip) - SEAM
        lead = None if last else (y[n:n + LEAD] + 0.5).clamp(0, 255).to(torch.uint8)
        y *= torch.tensor([w[i] for i in sp], device=y.device).view(-1, 1, 1, 1)
        if tail is not None:
            y[:SEAM] += tail
        tail = None if last else y[n:].clone()
        done = (y[:n] + 0.5).clamp(0, 255).to(torch.uint8)
        for i in range(n):
            sink(start + i, done[i])
            frames.release(start + i)
        start += n
        return clip[n:]

    for batch in frames.iter_batches():
        held += batch
        while len(held) > CLIP:
            rest = held[CLIP:]
            held = emit(held[:CLIP], False) + rest
    if held:
        emit(held, True)
    return start
