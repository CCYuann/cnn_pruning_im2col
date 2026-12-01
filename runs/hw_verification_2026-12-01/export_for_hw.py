#!/usr/bin/env python3
"""Export r90 (seeds 0/1/2) under the frozen software Q15 flow with 8-bit conv multipliers, for the hardware exporter.

Flow = q15_plan_z.quantize for ResNet34 (CLE k<=8, MSE ranges on order[5000:7048], bias correction on its first 256)
with every conv multiplier rounded to 8 significant bits when the conv is built, so bias correction sees it
(m8 = ((m + 64) >> 7) << 7, same values as hardware quantization_v2.q15_to_m8). Identity requant and head stay Q15.

Per seed, in export/seed<N>/:
  payload.pt        model/num_classes/image_size/tm/model_state_dict (after CLE)/pruning_layers, as the hardware
                    repo's experiments/r90_quantization/run_r90.py make_payload builds it
  scales.csv        layer, bn, output_channel, input_scale, weight_scale, output_scale, bias_int32 (floats as repr)
  graph.json        final_scale (--graph-final-scale) and logit_scale (--graph-logit-scale), repr
  golden_val_logits.npz   int8 logits + labels for validation order[:5000]
  golden_layers.npz       first 8 validation images: input int8 and every conv's requantized output before clamp
Validation and calibration only; no test images are read. Run from the repo root.
"""
import csv, json, sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, "scripts")
import q15_plan_z as z  # noqa: E402
import int8_hw_spec_eval as hw  # noqa: E402
from dataset_pruning_worker import DATA  # noqa: E402

OUT = Path(__file__).parent/"export"
ROOT = Path("runs/other_datasets")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXPECTED_VAL = {0: 0.7504, 1: 0.7444, 2: 0.7478}  # results.json val_m8_pre
GOLDEN_IMAGES = 8


def m8(mult):
    return ((mult + 64) >> 7) << 7


original_init = hw.IntConv.__init__


def recording_init(self, conv, bn, s_in, s_out, device, stats):
    original_init(self, conv, bn, s_in, s_out, device, stats)
    gain = bn.weight.detach().double()/(bn.running_var.detach().double()+bn.eps).sqrt()
    folded = conv.weight.detach().double()*gain[:, None, None, None]
    bias = bn.bias.detach().double()-gain*bn.running_mean.detach().double()
    maxima = folded.flatten(1).abs().amax(1)
    scale = torch.where(maxima > 0, maxima/127, torch.ones_like(maxima))
    scale = torch.maximum(scale, bias.abs()/(s_in*2**hw.BIAS_BITS))
    assert torch.equal(hw.ties_away(folded/scale[:, None, None, None]).clamp(-127, 127).to(self.weight.device), self.weight)
    self.conv, self.s_in, self.weight_scale = conv, float(s_in), scale.tolist()
    self.multiplier = m8(self.multiplier)


def named_ops(model, integer):
    names = {id(m): n for n, m in model.named_modules()}
    ops = [integer.stem]
    for branch, last, short, *_ in integer.items:
        ops += branch + [last] + ([short] if short is not None else [])
    return [(names[id(op.conv)], op) for op in ops]


def bn_name(conv_name):
    if conv_name == "conv1":
        return "bn1"
    if conv_name.endswith("downsample.0"):
        return conv_name[:-1]+"1"
    prefix, conv = conv_name.rsplit(".", 1)
    return f"{prefix}.bn{conv[4:]}"


@torch.inference_mode()
def forward(integer, images, record=None):
    x = hw.ties_away(images.to(dev).double()/integer.scale["input"]).clamp(-127, 127).long()
    if record is not None:
        record["input"] = x.cpu().numpy().astype(np.int8)
    out = integer.stem(x)
    if record is not None:
        record[integer.stem.name] = out.cpu().numpy().astype(np.int32)
    x = out.clamp(0, 127)
    for ops, last, short, multiplier, right_shift in integer.items:
        identity = x
        for op in ops:
            y = op(x)
            if record is not None:
                record[op.name] = y.cpu().numpy().astype(np.int32)
            x = y.clamp(0, 127)
        main = last(x)
        side = short(identity) if short is not None else hw.requant(identity, multiplier, right_shift)
        if record is not None:
            record[last.name] = main.cpu().numpy().astype(np.int32)
            if short is not None:
                record[short.name] = side.cpu().numpy().astype(np.int32)
        x = (main+side).clamp(0, 127)
    return integer.head(x)


def main():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*DATA["cifar100"]["norm"])])
    train = datasets.CIFAR100("data", train=True, transform=tf)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(0)).tolist()
    kw = dict(batch_size=256, shuffle=False, num_workers=2)
    cal = DataLoader(Subset(train, order[5000:7048]), **kw)
    val = DataLoader(Subset(train, order[:5000]), **kw)
    summary = {}
    for seed in (0, 1, 2):
        run = f"cifar100_resnet34_seed{seed}_gradual_r90_floor"
        model = z.core.make_model("resnet34", 100, 32).to(dev).eval()
        model.load_state_dict(torch.load(ROOT/run/"final_model.pt", map_location=dev, weights_only=False))
        masks = torch.load(ROOT/run/"masks.pt", map_location="cpu", weights_only=False)
        hw.IntConv.__init__ = recording_init
        try:
            integer = z.quantize("resnet34", model, cal, dev)
        finally:
            hw.IntConv.__init__ = original_init
        ops = named_ops(model, integer)
        for name, op in ops:
            op.name = name
        out = OUT/f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)

        rows = []
        for name, op in ops:
            for c, ws in enumerate(op.weight_scale):
                rows.append(dict(layer=name, bn=bn_name(name), output_channel=c, input_scale=repr(op.s_in),
                                 weight_scale=repr(ws), output_scale=repr(float(op.s_out)),
                                 bias_int32=int(op.bias.flatten()[c])))
        with (out/"scales.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        final_scale = float(integer.scale["layer4.2.out"])
        graph = dict(final_scale=repr(final_scale), logit_scale=repr(float(integer.logit_scale)),
                     input_scale=repr(float(integer.scale["input"])), conv_multiplier_bits=8,
                     flow="q15_plan_z.quantize resnet34 + m8 at build (bias correction under m8)")
        (out/"graph.json").write_text(json.dumps(graph, indent=1))

        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        layers = {}
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Conv2d):
                continue
            cm = masks[name].bool().cpu()
            shape = tuple(module.weight.shape[1:])
            full = cm.repeat_interleave(8, 0).reshape(module.weight.shape)
            if torch.count_nonzero(state[f"{name}.weight"][~full]):
                raise ValueError(f"{name}: nonzero weight outside the mask after CLE")
            layers[name] = dict(cluster_masks=[cm[c].reshape(shape) for c in range(cm.shape[0])],
                                filter_groups=[list(range(8*c, 8*c+8)) for c in range(cm.shape[0])], full_mask=full)
        torch.save(dict(model="resnet34", num_classes=100, image_size=32, tm=8, model_state_dict=state,
                        pruning_layers=layers, prune_ratio=0.9, filter_grouping="contiguous",
                        criterion="gradual+floor r90, CLE applied (software frozen Q15 flow)"), out/"payload.pt")

        logits, labels = [], []
        for x, y in val:
            logits.append(forward(integer, x).cpu().numpy().astype(np.int8))
            labels.append(y.numpy())
        logits, labels = np.concatenate(logits), np.concatenate(labels)
        acc = float((logits.argmax(1) == labels).mean())
        if abs(acc-EXPECTED_VAL[seed]) > 1e-9:
            raise RuntimeError(f"seed {seed}: validation {acc} differs from the earlier m8-pre run {EXPECTED_VAL[seed]}")
        np.savez_compressed(out/"golden_val_logits.npz", logits=logits, labels=labels,
                            image_index=np.array(order[:5000]))
        record = {}
        forward(integer, torch.stack([train[i][0] for i in order[:GOLDEN_IMAGES]]), record)
        np.savez_compressed(out/"golden_layers.npz", image_index=np.array(order[:GOLDEN_IMAGES]), **record)
        summary[seed] = dict(val_correct=int((logits.argmax(1) == labels).sum()), val_acc=acc, convs=len(ops),
                             csv_rows=len(rows), final_scale=graph["final_scale"], logit_scale=graph["logit_scale"],
                             peak_acc=integer.stats["peak"])
        print(seed, summary[seed], flush=True)
    (OUT/"SUMMARY.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
