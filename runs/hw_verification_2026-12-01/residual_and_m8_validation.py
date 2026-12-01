#!/usr/bin/env python3
"""r90 (CIFAR-100 ResNet34 gradual+floor 90%, seeds 0/1/2): validation-only checks for the hardware verification plan.

1. Residual interface: how often the requantized main-branch output (last conv of a block) and the downsample conv
   output leave [-127, 127] before the wide residual add, and what validation accuracy would be if the hardware's
   saturated int8 outputs were used instead (option C in the plan).
2. Hardware candidate 13 (8-bit multiplier) under the frozen software Q15 flow (CLE, MSE ranges, bias correction):
   every conv multiplier m (Q15) is rounded to 8 significant bits, m8 = ((m + 64) >> 7) << 7, exactly as the hardware
   repo defines it (q15_to_m8 / run_r90.py make_variant). Identity requant and the integer head stay Q15 (Host side).
     post : the frozen Q15 model, multipliers rounded afterwards (like the hardware experiment)
     pre  : multipliers rounded when each conv is built, so bias correction sees them
Validation only (train order[:5000]); calibration order[5000:7048]; no test images are read.
Run from the repo root. Writes results.json next to this file.
"""
import json, sys, time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, "scripts")
import q15_plan_z as z  # noqa: E402
import int8_hw_spec_eval as hw  # noqa: E402
from dataset_pruning_worker import DATA  # noqa: E402

OUT = Path(__file__).parent
ROOT = Path("runs/other_datasets")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def m8(mult):
    return ((mult + 64) >> 7) << 7


def conv_ops(integer):
    ops = [integer.stem]
    for branch, last, short, *_ in integer.items:
        ops += branch + [last] + ([short] if short is not None else [])
    return ops


@torch.inference_mode()
def run(integer, loader, labels, saturate=False, stats=None):
    """IntegerResNet.__call__ with optional int8 saturation of the block's last conv and downsample conv."""
    correct, seen = 0, 0
    for x, y in loader:
        x = hw.ties_away(x.to(dev).double()/integer.scale["input"]).clamp(-127, 127).long()
        x = integer.stem(x).clamp(0, 127)
        for b, (ops, last, short, multiplier, right_shift) in enumerate(integer.items):
            identity = x
            for op in ops:
                x = op(x).clamp(0, 127)
            main = last(x)
            side = short(identity) if short is not None else hw.requant(identity, multiplier, right_shift)
            if stats is not None:
                s = stats.setdefault(b, dict(main_out=0, side_out=0, elems=0, changed=0, has_short=short is not None))
                s["main_out"] += int((main.abs() > 127).sum())
                if short is not None:
                    s["side_out"] += int((side.abs() > 127).sum())
                s["elems"] += main.numel()
                sat_side = side.clamp(-127, 127) if short is not None else side
                s["changed"] += int(((main+side).clamp(0, 127) != (main.clamp(-127, 127)+sat_side).clamp(0, 127)).sum())
            if saturate:
                main = main.clamp(-127, 127)
                if short is not None:
                    side = side.clamp(-127, 127)
            x = (main+side).clamp(0, 127)
        correct += int((integer.head(x).argmax(1).cpu() == y).sum())
        seen += len(y)
    return correct/seen


def main():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*DATA["cifar100"]["norm"])])
    train = datasets.CIFAR100("data", train=True, transform=tf)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(0)).tolist()
    kw = dict(batch_size=256, shuffle=False, num_workers=2)
    cal = DataLoader(Subset(train, order[5000:7048]), **kw)
    val = DataLoader(Subset(train, order[:5000]), **kw)
    saved = {r["run"]: r for f in ("TEST_Q15_PLAN_Z_part_a.csv", "TEST_Q15_PLAN_Z_part_b.csv")
             for r in __import__("csv").DictReader(open(ROOT/f))}
    original_init = hw.IntConv.__init__

    def load(run):
        m = z.core.make_model("resnet34", 100, 32).to(dev).eval()
        m.load_state_dict(torch.load(ROOT/run/"final_model.pt", map_location=dev, weights_only=False))
        return m

    out = {}
    for seed in (0, 1, 2):
        t0 = time.time()
        run_name = f"cifar100_resnet34_seed{seed}_gradual_r90_floor"
        hw.IntConv.__init__ = original_init
        q15 = z.quantize("resnet34", load(run_name), cal, dev)
        stats = {}
        acc_q15 = run(q15, val, None, stats=stats)
        acc_sat = run(q15, val, None, saturate=True)
        for op in conv_ops(q15):
            op.multiplier = m8(op.multiplier)
        acc_post = run(q15, val, None)

        def init_m8(self, *a, **k):
            original_init(self, *a, **k)
            self.multiplier = m8(self.multiplier)
        hw.IntConv.__init__ = init_m8
        pre = z.quantize("resnet34", load(run_name), cal, dev)
        hw.IntConv.__init__ = original_init
        acc_pre = run(pre, val, None)
        shifts = torch.cat([o.right_shift.flatten().cpu() for o in conv_ops(pre)])
        out[seed] = dict(run=run_name, saved_val_q15=float(saved[run_name]["val_q15"]), val_q15=acc_q15,
                         val_q15_saturated_branch=acc_sat, val_m8_post=acc_post, val_m8_pre=acc_pre,
                         max_right_shift_q15=int(shifts.max()), max_right_shift_m8=int(shifts.max())-7,
                         blocks={str(k): v for k, v in stats.items()}, seconds=round(time.time()-t0, 1))
        tot = {k: sum(v[k] for v in stats.values()) for k in ("main_out", "side_out", "elems", "changed")}
        print(f"seed {seed}: val Q15 {acc_q15:.4f} (saved {out[seed]['saved_val_q15']:.4f}) | saturated branch {acc_sat:.4f} | "
              f"m8 post {acc_post:.4f} pre {acc_pre:.4f} | main>127 {tot['main_out']}/{tot['elems']} "
              f"side>127 {tot['side_out']} changed outputs {tot['changed']} | {out[seed]['seconds']}s", flush=True)
    (OUT/"results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
