#!/usr/bin/env python3
"""V1c pure-shift requant (hardware QUANT_MULTIPLIER_BITS=0, now the RTL default) inside the software flow.

Flow = q15_plan_z.quantize for ResNet34 (CLE k<=8, MSE ranges on order[5000:7048], bias correction on its first 256),
with every conv built as V1c (hardware docs/POT_REQUANT_PLAN.md section 2, implemented independently here):
  n      = floor(log2(127*s_out / (s_in*max|w_c|)));  s_w' = 2^-n * s_out/s_in
  q_w    = ties_away(w / s_w')          (n -= 1 if any |q_w| > 127, float boundary)
  bias_q = ties_away(b / (s_in*s_w'))
  n > 23 or max|w_c| == 0: q_w = 0, n = 0, bias_q = ties_away(b / s_out)      (dead-channel rule)
  n < 0: fail
  y      = (acc + bias_q + (n>0 ? 2^(n-1) : 0)) >> n   (arithmetic, floor = round-half-up), then clamp as before
Bias correction runs after V1c (it adjusts bias_q in units of s_in*s_w', or s_out for dead channels).
Identity requant and head stay Q15 (Host). The derivation is cross-checked against the hardware repo's
scripts/quantization_pot.derive_static_layer (read-only scratch clone) on the same float inputs.

Validation (order[:5000]) and calibration only; no test images. Writes export_pot/ and pot_v1c_results.json.
Run from the repo root.
"""
import csv, json, math, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, str(Path(__file__).parent))
import q15_plan_z as z  # noqa: E402
import int8_hw_spec_eval as hw  # noqa: E402
import export_for_hw as ex  # noqa: E402

HW_SCRIPTS = "/tmp/claude-1006/-home-yenmh3-11457019/c7e4087e-d810-4906-a9f2-2e1b47e46154/scratchpad/hwlatest/scripts"
sys.path.insert(0, HW_SCRIPTS)  # the user's local hardware checkout is also importable and is older; prefer the clone
sys.modules.pop("quantization_v2", None)
import quantization_pot as hwpot  # noqa: E402
assert hwpot.__file__.startswith(HW_SCRIPTS) and sys.modules["quantization_v2"].__file__.startswith(HW_SCRIPTS)
sys.path.remove(HW_SCRIPTS)

N_MAX = 23
OUT = Path(__file__).parent/"export_pot"
dev = ex.dev
original_call = hw.IntConv.__call__


def pot_init(self, conv, bn, s_in, s_out, device, stats):
    gain = bn.weight.detach().double()/(bn.running_var.detach().double()+bn.eps).sqrt()
    folded = conv.weight.detach().double()*gain[:, None, None, None]
    bias = bn.bias.detach().double()-gain*bn.running_mean.detach().double()
    s_in, s_out = float(s_in), float(s_out)
    wmax = folded.flatten(1).abs().amax(1)
    n = torch.floor(torch.log2(127*s_out/(s_in*torch.where(wmax > 0, wmax, torch.ones_like(wmax))))).long()
    n = torch.where(wmax > 0, n, torch.zeros_like(n))
    for _ in range(2):
        ws = torch.pow(2., -n.double())*s_out/s_in
        q = hw.ties_away(folded/ws[:, None, None, None])
        over = q.flatten(1).abs().amax(1) > 127
        if not over.any():
            break
        n = torch.where(over, n-1, n)
    else:
        raise ArithmeticError("boundary correction did not converge")
    if (n < 0).any():
        raise OverflowError(f"n < 0 in channels {torch.nonzero(n < 0).flatten().tolist()}")
    bias_q = hw.ties_away(bias/(s_in*ws)).long()
    dead = (n > N_MAX) | (wmax == 0)
    q = torch.where(dead[:, None, None, None], torch.zeros_like(q), q)
    bias_q = torch.where(dead, hw.ties_away(bias/s_out).long(), bias_q)
    raw_n = n.clone()
    n = torch.where(dead, torch.zeros_like(n), n)
    unit = torch.where(dead, torch.full_like(ws, s_out), s_in*ws)

    ref = hwpot.derive_static_layer(folded, bias, s_in, s_out)  # hardware's implementation, same inputs
    assert torch.equal(ref.weights.long(), q.long()) and torch.equal(ref.right_shift, n), "derivation differs from hardware"
    assert torch.equal(ref.bias_pot, bias_q+torch.where(n > 0, 1 << (n-1).clamp_min(0), torch.zeros_like(n)))

    self.weight = q.to(device)
    self.bias = bias_q.to(device)[None, :, None, None]
    self.right_shift = n.to(device)[None, :, None, None]
    self.multiplier = None
    self.stride, self.padding, self.stats = conv.stride, conv.padding, stats
    self.unit, self.s_out = unit.to(device)[None, :, None, None], s_out
    self.conv, self.s_in, self.weight_scale = conv, s_in, ws.tolist()
    self.dead, self.raw_n = dead.tolist(), raw_n.tolist()
    stats.setdefault("n", []).extend(raw_n.tolist())
    stats["dead"] = stats.get("dead", 0)+int(dead.sum())


def offset(n):
    return torch.where(n > 0, 1 << (n-1).clamp_min(0), torch.zeros_like(n))


def pot_call(self, x):
    acc = F.conv2d(x.double(), self.weight, stride=self.stride, padding=self.padding).round().long()
    biased = acc+self.bias+offset(self.right_shift)
    self.stats["peak"] = max(self.stats["peak"], int(biased.abs().amax()))
    return biased >> self.right_shift


F = hw.F


def main():
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
    from dataset_pruning_worker import DATA
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*DATA["cifar100"]["norm"])])
    train = datasets.CIFAR100("data", train=True, transform=tf)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(0)).tolist()
    kw = dict(batch_size=256, shuffle=False, num_workers=2)
    cal = DataLoader(Subset(train, order[5000:7048]), **kw)
    val = DataLoader(Subset(train, order[:5000]), **kw)
    m8_val = json.loads((ex.OUT/"SUMMARY.json").read_text())
    results = {}
    for seed in (0, 1, 2):
        run = f"cifar100_resnet34_seed{seed}_gradual_r90_floor"
        model = z.core.make_model("resnet34", 100, 32).to(dev).eval()
        model.load_state_dict(torch.load(ex.ROOT/run/"final_model.pt", map_location=dev, weights_only=False))
        hw.IntConv.__init__, hw.IntConv.__call__ = pot_init, pot_call
        try:
            integer = z.quantize("resnet34", model, cal, dev)
            ops = ex.named_ops(model, integer)
            for name, op in ops:
                op.name = name
            logits, labels = [], []
            for x, y in val:
                logits.append(ex.forward(integer, x).cpu().numpy().astype(np.int8))
                labels.append(y.numpy())
            logits, labels = np.concatenate(logits), np.concatenate(labels)
            record = {}
            ex.forward(integer, torch.stack([train[i][0] for i in order[:ex.GOLDEN_IMAGES]]), record)
        finally:
            hw.IntConv.__init__, hw.IntConv.__call__ = ex.original_init, original_call
        correct = int((logits.argmax(1) == labels).sum())
        out = OUT/f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for name, op in ops:
            for c in range(len(op.weight_scale)):
                n = int(op.right_shift.flatten()[c])
                rows.append(dict(layer=name, bn=ex.bn_name(name), output_channel=c, input_scale=repr(op.s_in),
                                 weight_scale=repr(op.weight_scale[c]), output_scale=repr(float(op.s_out)),
                                 right_shift=n, bias_q=int(op.bias.flatten()[c]),
                                 bias_pot=int(op.bias.flatten()[c])+(1 << (n-1) if n > 0 else 0),
                                 dead=int(op.dead[c])))
        with (out/"scales_pot.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(out/"golden_val_logits_pot.npz", logits=logits, labels=labels, image_index=np.array(order[:5000]))
        np.savez_compressed(out/"golden_layers_pot.npz", image_index=np.array(order[:ex.GOLDEN_IMAGES]), **record)
        raw = np.array(integer.stats["n"])
        live = raw[raw <= N_MAX]
        results[seed] = dict(
            val_correct=correct, val_acc=correct/5000, m8_val_correct=m8_val[str(seed)]["val_correct"],
            delta_vs_m8_pp=(correct-m8_val[str(seed)]["val_correct"])/50,
            channels=len(raw), dead_channels=integer.stats["dead"], n_min=int(raw.min()), n_live_max=int(live.max()),
            n_live_pct_5_23=float(((live >= 5) & (live <= 23)).mean()*100),
            peak_acc_plus_bias=integer.stats["peak"], peak_bits_signed=math.ceil(math.log2(integer.stats["peak"]+1))+1,
            max_abs_bias_pot=max(abs(r["bias_pot"]) for r in rows),
            agree_with_m8_argmax=int((logits.argmax(1) == np.load(ex.OUT/f"seed{seed}/golden_val_logits.npz")["logits"].argmax(1)).sum()),
            logit_ties=int(((logits == logits.max(1, keepdims=True)).sum(1) > 1).sum()))
        print(seed, results[seed], flush=True)
    (Path(__file__).parent/"pot_v1c_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
