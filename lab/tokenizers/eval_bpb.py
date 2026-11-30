# F19.1: mide BPB de un checkpoint en el corpus de pretraining.
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from train_gpu_fair import TransformerLM, evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", type=int, default=384)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--variant", choices=["classic", "modern"], default="classic")
    args = parser.parse_args()

    payload = json.loads(Path(args.data).read_text(encoding="utf-8"))
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    model = TransformerLM(
        vocabulary, args.blocks, args.hidden, args.model, args.heads,
        norm_kind="rms" if args.variant == "modern" else "layer",
        ffn_kind="swiglu" if args.variant == "modern" else "relu",
        activation_checkpoint=True,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    result = {"checkpoint": args.checkpoint, "data": args.data}
    for split in ["testSets", "validationSets"]:
        values = {}
        for domain, tokens in payload[split].items():
            values[domain] = evaluate(
                model,
                torch.tensor(tokens, dtype=torch.long, device=device),
                payload["bytes"][domain],
            )
        result[split] = values
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
