# Evalúa un checkpoint contra f18-expanded-bpe sin reentrenar.
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_fair import TransformerLM

DATA = Path("data")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", type=int, default=384)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--variant", choices=["classic", "modern"], default="classic")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--data", default="f18-expanded-bpe")
    args = parser.parse_args()
    payload = json.loads((DATA / f"gpu/{args.data}.json").read_text(encoding="utf-8"))
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = TransformerLM(
        payload["vocabulary"], args.blocks, args.hidden, args.model, args.heads,
        norm_kind="rms" if args.variant == "modern" else "layer",
        ffn_kind="swiglu" if args.variant == "modern" else "relu",
        activation_checkpoint=False,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    domain = {}
    total_loss = 0.0
    total_bytes = 0
    for name, tokens in payload["testSets"].items():
        data = torch.tensor(tokens, dtype=torch.long, device=device)
        total = 0.0
        count = 0
        with torch.no_grad():
            for start in range(0, len(data) - args.context - 1, args.context):
                x = data[start : start + args.context][None, :]
                y = data[start + 1 : start + args.context + 1][None, :]
                loss = F.cross_entropy(model(x).view(-1, payload["vocabulary"]), y.view(-1))
                total += loss.item()
                count += 1
        domain[name] = (total / max(1, count)) * len(data) / payload["bytes"][name] / math.log(2)
        total_loss += total
        total_bytes += payload["bytes"][name]
    result = {
        "checkpoint": args.checkpoint,
        "parameters": sum(p.numel() for p in model.parameters()),
        "domainBpb": domain,
        "bpb_test": sum(domain[name] * payload["bytes"][name] for name in domain) / total_bytes,
    }
    Path(args.out).write_text(json.dumps([result], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
