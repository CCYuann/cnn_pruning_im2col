#!/usr/bin/env python3
"""Pick the validation images for the closed-loop test (plan item 4), per r90 seed, from the delivered model
(export_for_hw.py flow: frozen Q15 + 8-bit conv multipliers with bias correction under m8).

Per seed, 32 images:
  - up to 12 where saturating the block's last conv / downsample output to int8 would change some output
    (residual overflow cases, the reason plan option A exists), most changed elements first
  - up to 8 whose int8 logits have a tie at the top
  - up to 4 where a conv output reaches the largest |requant| value seen (extremes)
  - the rest: fixed random (seed 0) validation images
Validation only (train order[:5000]). Writes closed_loop_images.json next to this file. Run from the repo root.
"""
import json, sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, "scripts")
sys.path.insert(0, str(Path(__file__).parent))
import q15_plan_z as z  # noqa: E402
import int8_hw_spec_eval as hw  # noqa: E402
from dataset_pruning_worker import DATA  # noqa: E402
import export_for_hw as ex  # noqa: E402

dev = ex.dev
N = 32


@torch.inference_mode()
def per_image(integer, x):
    x = hw.ties_away(x.to(dev).double()/integer.scale["input"]).clamp(-127, 127).long()
    out = integer.stem(x)
    peak = out.abs().flatten(1).amax(1)
    x = out.clamp(0, 127)
    changed = torch.zeros(len(x), dtype=torch.long, device=dev)
    for ops, last, short, multiplier, right_shift in integer.items:
        identity = x
        for op in ops:
            y = op(x)
            peak = torch.maximum(peak, y.abs().flatten(1).amax(1))
            x = y.clamp(0, 127)
        main = last(x)
        side = short(identity) if short is not None else hw.requant(identity, multiplier, right_shift)
        peak = torch.maximum(peak, main.abs().flatten(1).amax(1))
        sat_side = side.clamp(-127, 127) if short is not None else side
        changed += ((main+side).clamp(0, 127) != (main.clamp(-127, 127)+sat_side).clamp(0, 127)).flatten(1).sum(1)
        x = (main+side).clamp(0, 127)
    logits = integer.head(x).long()
    top = logits.max(1).values
    tie = (logits == top[:, None]).sum(1) > 1
    return changed.cpu(), tie.cpu(), peak.cpu(), logits.argmax(1).cpu()


def main():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*DATA["cifar100"]["norm"])])
    train = datasets.CIFAR100("data", train=True, transform=tf)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(0)).tolist()
    kw = dict(batch_size=256, shuffle=False, num_workers=2)
    cal = DataLoader(Subset(train, order[5000:7048]), **kw)
    val = DataLoader(Subset(train, order[:5000]), **kw)
    out = {}
    for seed in (0, 1, 2):
        run = f"cifar100_resnet34_seed{seed}_gradual_r90_floor"
        model = z.core.make_model("resnet34", 100, 32).to(dev).eval()
        model.load_state_dict(torch.load(ex.ROOT/run/"final_model.pt", map_location=dev, weights_only=False))
        hw.IntConv.__init__ = ex.recording_init
        try:
            integer = z.quantize("resnet34", model, cal, dev)
        finally:
            hw.IntConv.__init__ = ex.original_init
        parts = [per_image(integer, x) for x, _ in val]
        changed, tie, peak, pred = (torch.cat([p[i] for p in parts]) for i in range(4))
        labels = torch.tensor([train.targets[i] for i in order[:5000]])
        acc = int((pred == labels).sum())/5000
        if abs(acc-ex.EXPECTED_VAL[seed]) > 1e-9:
            raise RuntimeError(f"seed {seed}: validation {acc} != delivered {ex.EXPECTED_VAL[seed]}")
        chosen, why = [], {}

        def take(idx, reason, k):
            for i in idx:
                if len([c for c in chosen if why[c] == reason]) >= k or len(chosen) >= N:
                    break
                if i not in why:
                    chosen.append(i)
                    why[i] = reason
        take([int(i) for i in torch.argsort(changed, descending=True) if changed[i] > 0], "residual_saturation_changes_output", 12)
        take([int(i) for i in torch.nonzero(tie).flatten()], "logit_top_tie", 8)
        take([int(i) for i in torch.argsort(peak, descending=True)], "largest_requant_magnitude", 4)
        g = torch.Generator().manual_seed(0)
        take([int(i) for i in torch.randperm(5000, generator=g)], "random", N)
        out[seed] = dict(val_correct=int((pred == labels).sum()),
                         counts=dict(images_with_residual_change=int((changed > 0).sum()), logit_ties=int(tie.sum())),
                         images=[dict(val_position=i, train_index=order[i], reason=why[i], label=int(labels[i]),
                                      pred=int(pred[i]), residual_changed_elements=int(changed[i]),
                                      logit_tie=bool(tie[i]), max_abs_requant=int(peak[i])) for i in chosen])
        print(seed, out[seed]["val_correct"], out[seed]["counts"], {r: sum(1 for c in chosen if why[c] == r) for r in set(why.values())}, flush=True)
    (Path(__file__).parent/"closed_loop_images.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
