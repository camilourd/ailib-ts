# F37: cabeza de inicio/fin sobre el pasaje.
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_fair import TransformerLM


class SpanHead(nn.Module):
    def __init__(self, base: TransformerLM) -> None:
        super().__init__()
        self.base = base
        self.start = nn.Linear(base.embedding.embedding_dim, 1)
        self.end = nn.Linear(base.embedding.embedding_dim, 1)

    def forward(self, tokens: torch.Tensor, passage_start: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.base.features(tokens)
        start = self.start(hidden).squeeze(-1)
        end = self.end(hidden).squeeze(-1)
        positions = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
        mask = positions < passage_start[:, None]
        start = start.masked_fill(mask, -1e9)
        end = end.masked_fill(mask, -1e9)
        return start, end


def load_rows(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))["rows"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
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
    parser.add_argument("--data", default="assistant-bpe-span")
    parser.add_argument("--train-base", action="store_true")
    parser.add_argument("--freeze-blocks", type=int, default=0)
    parser.add_argument("--save-every", action="store_true")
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
    if not args.train_base and args.freeze_blocks == 0:
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        base.eval()
    elif args.freeze_blocks > 0:
        for name, parameter in base.named_parameters():
            if name.startswith("embedding") or any(name.startswith(f"blocks.{index}.") for index in range(args.freeze_blocks)):
                parameter.requires_grad_(False)
        base.train()
    model = SpanHead(base).to(device)
    if args.train_base or args.freeze_blocks > 0:
        model.train()
    train = load_rows(f"data/{args.data}-train.json")
    validation = load_rows(f"data/{args.data}-validation.json")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(1)
    best = -1.0
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(train), generator=generator).tolist()
        total = 0.0
        count = 0
        for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
            rows = [train[index] for index in order[start : start + args.batch_size]]
            length = max(len(row["input"]) for row in rows)
            inputs = torch.zeros((len(rows), length), dtype=torch.long, device=device)
            passage_start = torch.zeros(len(rows), dtype=torch.long, device=device)
            starts = torch.zeros(len(rows), dtype=torch.long, device=device)
            ends = torch.zeros(len(rows), dtype=torch.long, device=device)
            for index, row in enumerate(rows):
                inputs[index, : len(row["input"])] = torch.tensor(row["input"], device=device)
                passage_start[index] = row["passageStart"]
                starts[index] = row["start"]
                ends[index] = row["end"]
            start_logits, end_logits = model(inputs, passage_start)
            loss = F.cross_entropy(start_logits, starts) + F.cross_entropy(end_logits, ends)
            loss.backward()
            total += loss.item()
            count += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f"paso {step}: {total / max(1, count):.4f}", flush=True)
        if args.save_every:
            correct = 0
            model.eval()
            with torch.no_grad():
                for row in validation:
                    inputs = torch.tensor([row["input"]], dtype=torch.long, device=device)
                    passage_start = torch.tensor([row["passageStart"]], dtype=torch.long, device=device)
                    start_logits, end_logits = model(inputs, passage_start)
                    correct += int(int(start_logits.argmax()) == row["start"] and int(end_logits.argmax()) == row["end"])
            exact = correct / max(1, len(validation))
            print(f"  validación {step}: {exact:.4f}", flush=True)
            if exact > best and args.save is not None:
                best = exact
                torch.save({"span": model.state_dict()}, args.save)
            model.train()

    correct = 0
    model.eval()
    with torch.no_grad():
        for row in validation:
            inputs = torch.tensor([row["input"]], dtype=torch.long, device=device)
            passage_start = torch.tensor([row["passageStart"]], dtype=torch.long, device=device)
            start_logits, end_logits = model(inputs, passage_start)
            correct += int(int(start_logits.argmax()) == row["start"] and int(end_logits.argmax()) == row["end"])
    result = {
        "checkpoint": args.checkpoint,
        "steps": args.steps,
        "rows": len(validation),
        "exactSpan": correct / max(1, len(validation)),
        "params": sum(p.numel() for p in model.parameters()),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.save is not None and not args.save_every:
        torch.save({"span": model.state_dict()}, args.save)
    print(result)


if __name__ == "__main__":
    main()
