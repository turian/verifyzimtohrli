"""Independent input order and quiet waveform contrasts from VerifyZim issue 157."""
from pathlib import Path
import sys
from time import monotonic

import torch
import torchzimtohrli
from torchzimtohrli.functional import zimtohrli

assert Path(torchzimtohrli.__file__).is_relative_to(sys.prefix)
torch.set_num_threads(1)
start = monotonic()
print(torch.__version__)
half = torch.tensor(0.5)
tie = torch.tensor(40.5)
levels = torch.stack([torch.tensor(0.), half.nextafter(-half), half, half.nextafter(tie),
                      torch.tensor(40.25), tie, tie.nextafter(2*tie), torch.tensor(41.)])
targets = levels[:, None].expand(-1, 5120) / 32768
tone = (10000 * ((torch.arange(5120) // 24) % 2 * 2 - 1)).float() / 32768
loud = tone.expand_as(targets)
preds = torch.cat([targets, loud, targets])
refs = torch.cat([targets, targets, loud])
n = len(levels)
with torch.inference_mode():
    batched = zimtohrli(preds, refs)
    reverse = zimtohrli(preds.flip(0), refs.flip(0)).flip(0)
    print("levels", levels.tolist(), "identity", batched[:n].tolist(),
          "leakage", batched[n:2*n].tolist(), "swapped", batched[2*n:].tolist())
    print("largest adjacent change", batched[n:2*n].diff().abs().max().item(),
          "40.5 change", (batched[n+5]-batched[n+6]).abs().item())
    single = []
    for i, (prediction, target) in enumerate(zip(preds, refs, strict=True), 1):
        single.append(zimtohrli(prediction, target))
        if i % 6 == 0:
            elapsed = monotonic() - start
            print(f"single {i}/{len(refs)} elapsed {elapsed:.2f}s remaining ~{elapsed*(len(refs)-i)/i:.2f}s")
    single = torch.stack(single)
    stereo = torch.stack((tone, -tone))
    zeros = torch.zeros_like(stereo)
    channels = zimtohrli(zeros, stereo)
    mixed = zimtohrli(zeros.mean(0), stereo.mean(0))
    print("channel distances", channels.tolist(), "mono", mixed.item())
    print("max reorder delta", (batched-reverse).abs().max().item(),
          "max single delta", (batched-single).abs().max().item())
    assert torch.isfinite(batched).all() and torch.isfinite(channels).all()
    assert (batched[:n] == 0).all() and batched[n] > 0
    assert (channels > 0).all() and mixed == 0
    for actual in (reverse, single):
        torch.testing.assert_close(actual, batched, atol=1e-6, rtol=0)

with torch.inference_mode():
    offsets = torch.tensor([0., .25, -.25, .5, -.5, 1., -1., 40.5, -40.5, 41., -41.])
    base = offsets[:, None].expand(-1, len(tone)) / 32768
    estimate = base + tone
    assert torch.equal(estimate - base, tone.expand_as(base))
    distances = zimtohrli(estimate, base)
    inverted = zimtohrli(-estimate, -base)
    print("shared DC", offsets.tolist(), "fixed residual", distances.tolist(),
          "sign delta", (inverted-distances).abs().max().item())
    assert torch.isfinite(distances).all() and (distances > 0).all()
    assert (zimtohrli(base, base) == 0).all()
    torch.testing.assert_close(inverted, distances, atol=1e-6, rtol=0)
