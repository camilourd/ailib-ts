# F46.1: clasificador real por variante de tokenizer.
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


def features(base, rows, device):
    values = []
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
            values.append(((hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)).cpu())
            labels.extend(row["label"] for row in batch)
    return torch.cat(values), torch.tensor(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--variant", choices=["classic", "modern"], default="classic")
    args = parser.parse_args()
    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    base = TransformerLM(
        vocabulary, 8, args.hidden, 384, 8,
        norm_kind="rms" if args.variant == "modern" else "layer",
        ffn_kind="swiglu" if args.variant == "modern" else "relu",
        activation_checkpoint=False,
    ).to(device)
    base.load_state_dict(checkpoint["model"])
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    base.eval()
    train_x, train_y = features(base, rows(f"classifier-real-{args.data}-train.json"), device)
    validation_x, validation_y = features(base, rows(f"classifier-real-{args.data}-validation.json"), device)
    classifier = nn.Linear(384, 3)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3)
    for epoch in range(500):
        loss = F.cross_entropy(classifier(train_x), train_y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if epoch % 100 == 0:
            print(f"época {epoch}: {loss.item():.4f}", flush=True)
    with torch.no_grad():
        predictions = classifier(validation_x).argmax(dim=-1)
        accuracy = float((predictions == validation_y).float().mean())
        per_class = [float((predictions[validation_y == label] == label).float().mean()) for label in range(3)]
    result = {
        "data": args.data,
        "checkpoint": args.checkpoint,
        "accuracy": accuracy,
        "narrativo": per_class[0],
        "tecnico": per_class[1],
        "codigo": per_class[2],
        "train": len(train_x),
        "validation": len(validation_x),
    }
    torch.save({"classifier": classifier.state_dict(), "result": result}, DATA / f"gpu/classifier-real-{args.data}.pt")
    print(result)


if __name__ == "__main__":
    main()
