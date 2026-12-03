#!/usr/bin/env python3
"""Closed-loop image list (plan item 4) for the pot (V1c) model of pot_v1c_validation.py.

Same selection rules as closed_loop_images.py (12 residual-saturation, 8 logit ties, 4 largest |requant|, rest random),
applied to the pot integer model. Validation only. Writes closed_loop_images_pot.json. Run from the repo root.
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
import closed_loop_images as cl  # noqa: E402
import pot_v1c_validation as pv  # noqa: E402

HERE = Path(__file__).parent


def main():
    expected = json.loads((HERE/"pot_v1c_results.json").read_text())
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*DATA["cifar100"]["norm"])])
    train = datasets.CIFAR100("data", train=True, transform=tf)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(0)).tolist()
    kw = dict(batch_size=256, shuffle=False, num_workers=2)
    cal = DataLoader(Subset(train, order[5000:7048]), **kw)
    val = DataLoader(Subset(train, order[:5000]), **kw)
    labels = torch.tensor([train.targets[i] for i in order[:5000]])
    out = {}
    for seed in (0, 1, 2):
        run = f"cifar100_resnet34_seed{seed}_gradual_r90_floor"
        model = z.core.make_model("resnet34", 100, 32).to(ex.dev).eval()
        model.load_state_dict(torch.load(ex.ROOT/run/"final_model.pt", map_location=ex.dev, weights_only=False))
        hw.IntConv.__init__, hw.IntConv.__call__ = pv.pot_init, pv.pot_call
        try:
            integer = z.quantize("resnet34", model, cal, ex.dev)
            parts = [cl.per_image(integer, x) for x, _ in val]
        finally:
            hw.IntConv.__init__, hw.IntConv.__call__ = ex.original_init, pv.original_call
        changed, tie, peak, pred = (torch.cat([p[i] for p in parts]) for i in range(4))
        correct = int((pred == labels).sum())
        if correct != expected[str(seed)]["val_correct"]:
            raise RuntimeError(f"seed {seed}: {correct} != pot_v1c_results {expected[str(seed)]['val_correct']}")
        chosen, why = [], {}

        def take(idx, reason, k):
            for i in idx:
                if len([c for c in chosen if why[c] == reason]) >= k or len(chosen) >= cl.N:
                    break
                if i not in why:
                    chosen.append(i)
                    why[i] = reason
        take([int(i) for i in torch.argsort(changed, descending=True) if changed[i] > 0], "residual_saturation_changes_output", 12)
        take([int(i) for i in torch.nonzero(tie).flatten()], "logit_top_tie", 8)
        take([int(i) for i in torch.argsort(peak, descending=True)], "largest_requant_magnitude", 4)
        g = torch.Generator().manual_seed(0)
        take([int(i) for i in torch.randperm(5000, generator=g)], "random", cl.N)
        out[seed] = dict(val_correct=correct, requant_format="pot (V1c)",
                         counts=dict(images_with_residual_change=int((changed > 0).sum()), logit_ties=int(tie.sum())),
                         images=[dict(val_position=i, train_index=order[i], reason=why[i], label=int(labels[i]),
                                      pred=int(pred[i]), residual_changed_elements=int(changed[i]),
                                      logit_tie=bool(tie[i]), max_abs_requant=int(peak[i])) for i in chosen])
        print(seed, correct, out[seed]["counts"], {r: sum(1 for c in chosen if why[c] == r) for r in set(why.values())}, flush=True)
    (HERE/"closed_loop_images_pot.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
