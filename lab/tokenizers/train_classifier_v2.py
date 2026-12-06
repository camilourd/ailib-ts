# F43: clasificador con features precomputadas.
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_fair import TransformerLM

DATA = Path("data")


def rows(path: str):
    return json.loads((DATA / path).read_text(encoding="utf-8"))["rows"]


def encode(base, rows, device):
    features = []
    labels = []
    with torch.no_grad():
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            length = max(len(row["input"]) for row in batch)
            tokens = torch.zeros((len(batch), length), dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), length), dtype=torch.float32, device=device)
            for index, row in enumerate(batch):
                tokens[index, : len(row["input"])] = torch.tensor(row["input"], device=device)
                mask[index, : len(row["input"])] = 1.0
            hidden = base.features(tokens)
            features.append(((hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)).cpu())
            labels.extend(row["label"] for row in batch)
    return torch.cat(features), torch.tensor(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="data/gpu/ckpt-classic15-f18.pt")
    parser.add_argument("--out", default="data/gpu/classifier-domain-v2.pt")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--model", type=int, default=384)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--variant", choices=["classic", "modern"], default="classic")
    parser.add_argument("--data", default="classifier-full")
    args = parser.parse_args()
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    base = TransformerLM(
        vocabulary, args.blocks, args.hidden, args.model, args.heads,
        norm_kind="rms" if args.variant == "modern" else "layer",
        ffn_kind="swiglu" if args.variant == "modern" else "relu",
        activation_checkpoint=False,
    ).to(device)
    base.load_state_dict(checkpoint["model"])
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    base.eval()
    train_x, train_y = encode(base, rows(f"{args.data}-train.json"), device)
    validation_x, validation_y = encode(base, rows(f"{args.data}-validation.json"), device)
    classifier = nn.Linear(args.model, 3)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3)
    for epoch in range(500):
        logits = classifier(train_x)
        loss = F.cross_entropy(logits, train_y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if epoch % 100 == 0:
            print(f"época {epoch}: {loss.item():.4f}", flush=True)
    with torch.no_grad():
        accuracy = float((classifier(validation_x).argmax(dim=-1) == validation_y).float().mean())
    result = {
        "train": len(train_x),
        "validation": len(validation_x),
        "accuracy": accuracy,
    }
    torch.save({"classifier": classifier.state_dict(), "result": result}, args.out)
    print(result)


if __name__ == "__main__":
    main()
