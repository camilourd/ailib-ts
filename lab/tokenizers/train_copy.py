# F35: pointer/copy head sobre el 15M congelado.
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_fair import TransformerLM


class CopyLM(nn.Module):
    def __init__(self, base: TransformerLM) -> None:
        super().__init__()
        self.base = base
        dimension = base.embedding.embedding_dim
        self.query = nn.Linear(dimension, dimension, bias=False)
        self.gate = nn.Linear(dimension, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.base.features(tokens)
        logits = self.base.output(hidden) if self.base.output is not None else F.linear(hidden, self.base.embedding.weight)
        vocabulary = logits.shape[-1]
        vocab_probs = torch.softmax(logits, dim=-1)
        source = self.base.embedding(tokens)
        scores = torch.matmul(self.query(hidden), source.transpose(1, 2)) / math.sqrt(hidden.shape[-1])
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        causal = positions[None, :] < positions[:, None]
        scores = scores.masked_fill(~causal[None, :, :], -1e9)
        copy_probs = torch.softmax(scores, dim=-1)
        copy_vocab = torch.zeros(
            tokens.shape[0], length, vocabulary, device=tokens.device
        ).scatter_add_(
            2,
            tokens[:, None, :].expand(-1, length, -1),
            copy_probs,
        )
        gate = torch.sigmoid(self.gate(hidden))
        return (1.0 - gate) * vocab_probs + gate * copy_vocab


def load_rows(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))["rows"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--save", default=None)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model", type=int, default=384)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--variant", choices=["classic", "modern"], default="classic")
    parser.add_argument("--train-base", action="store_true")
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
    if not args.train_base:
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        base.eval()
    model = CopyLM(base).to(device)
    if args.train_base:
        model.train()
    train = load_rows(f"data/{args.data}-train.json")
    validation = load_rows(f"data/{args.data}-validation.json")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(1)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(train), generator=generator).tolist()
        total = 0.0
        count = 0
        for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
            rows = [train[index] for index in order[start : start + args.batch_size]]
            length = max(len(row["input"]) for row in rows)
            inputs = torch.zeros((len(rows), length), dtype=torch.long, device=device)
            labels = torch.full((len(rows), length), -100, dtype=torch.long, device=device)
            for index, row in enumerate(rows):
                inputs[index, : len(row["input"])] = torch.tensor(row["input"], device=device)
                labels[index, : len(row["labels"])] = torch.tensor(row["labels"], device=device)
            probs = model(inputs)
            safe = labels.clamp_min(0).unsqueeze(-1)
            nll = -torch.log(probs.gather(-1, safe).squeeze(-1) + 1e-9)
            mask = labels != -100
            loss = (nll * mask).sum() / mask.sum().clamp_min(1)
            loss.backward()
            total += loss.item()
            count += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f"paso {step}: {total / max(1, count):.4f}", flush=True)

    correct = 0
    model.eval()
    with torch.no_grad():
        for row in validation:
            index = next(i for i, label in enumerate(row["labels"]) if label != -100)
            prompt = torch.tensor([row["input"][:index]], dtype=torch.long, device=device)
            probs = model(prompt)[0, -1]
            correct += int(int(probs.argmax().item()) == row["labels"][index])
    result = {
        "checkpoint": args.checkpoint,
        "data": args.data,
        "steps": args.steps,
        "rows": len(validation),
        "firstTokenAccuracy": correct / max(1, len(validation)),
        "params": sum(p.numel() for p in model.parameters()),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.save is not None:
        torch.save({"copy": model.state_dict()}, args.save)
    print(result)


if __name__ == "__main__":
    main()
