# F18.2: SFT del asistente extractivo sobre un checkpoint base.
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_fair import CONTEXT, TransformerLM, evaluate

DATA = Path("data")


def load_rows(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))["rows"]


def batch(rows, batch_size: int, generator):
    order = torch.randperm(len(rows), generator=generator).tolist()
    for start in range(0, len(order) - batch_size + 1, batch_size):
        selected = [rows[index] for index in order[start : start + batch_size]]
        length = max(len(row["input"]) for row in selected)
        inputs = torch.zeros((len(selected), length), dtype=torch.long)
        labels = torch.full((len(selected), length), -100, dtype=torch.long)
        for index, row in enumerate(selected):
            inputs[index, : len(row["input"])] = torch.tensor(row["input"])
            labels[index, : len(row["labels"])] = torch.tensor(row["labels"])
        yield inputs, labels


def rollout_loss(model, rows, generator, device, vocabulary, size):
    chosen = [rows[index] for index in torch.randperm(len(rows), generator=generator)[:size].tolist()]
    total = torch.zeros((), device=device)
    count = 0
    for row in chosen:
        index = next(i for i, label in enumerate(row["labels"]) if label != -100)
        prompt = row["input"][:index]
        target = row["labels"][index:]
        if len(target) < 2:
            continue
        sequence = list(prompt)
        with torch.no_grad():
            for _ in range(min(len(target), 20)):
                window = torch.tensor([sequence[-CONTEXT:]], dtype=torch.long, device=device)
                sequence.append(int(model(window)[0, -1].argmax().item()))
        generated = sequence[len(prompt) :]
        inputs = torch.tensor([prompt + generated[:-1]], dtype=torch.long, device=device)
        labels = torch.tensor([[-100] * max(0, len(prompt) - 1) + target[: len(generated)]], dtype=torch.long, device=device)
        logits = model(inputs)
        total = total + F.cross_entropy(
            logits.reshape(-1, vocabulary), labels.reshape(-1), ignore_index=-100
        )
        count += 1
    return total / max(1, count)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--save", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--model", type=int, default=384)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=960)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--variant", choices=["classic", "modern"], default="modern")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--replay-data", default=None)
    parser.add_argument("--replay-weight", type=float, default=0.0)
    parser.add_argument("--start-token", action="store_true")
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--first-token-weight", type=float, default=1.0)
    parser.add_argument("--rollout-weight", type=float, default=0.0)
    parser.add_argument("--rollout-size", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    old_vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    vocab_size = old_vocabulary + (1 if args.start_token else 0)
    train = load_rows(f"{args.data}-train.json")
    validation = load_rows(f"{args.data}-validation.json")
    if args.start_token:
        def with_start(rows):
            result = []
            for row in rows:
                index = next(i for i, label in enumerate(row["labels"]) if label != -100)
                result.append({
                    "input": row["input"][:index] + [old_vocabulary] + row["input"][index:],
                    "labels": [-100] * (index + 1) + row["labels"][index:],
                    "answer": row.get("answer", ""),
                })
            return result
        train = with_start(train)
        validation = with_start(validation)
    state = checkpoint["model"]
    if args.start_token:
        old_embedding = state["embedding.weight"]
        start_embedding = old_embedding.mean(dim=0, keepdim=True)
        state["embedding.weight"] = torch.cat([old_embedding, start_embedding], dim=0)
        if "output.weight" in state:
            old_output = state["output.weight"]
            state["output.weight"] = torch.cat([old_output, old_output.mean(dim=0, keepdim=True)], dim=0)
            state["output.bias"] = torch.cat([state["output.bias"], torch.zeros(1, device=device)])
    model = TransformerLM(
        vocab_size, args.blocks, args.hidden, args.model, args.heads,
        norm_kind="rms" if args.variant == "modern" else "layer",
        ffn_kind="swiglu" if args.variant == "modern" else "relu",
        activation_checkpoint=args.activation_checkpoint,
    ).to(device)
    model.load_state_dict(state)
    vocabulary = vocab_size
    replay = None
    if args.replay_data is not None and args.replay_weight > 0:
        payload = json.loads(Path(args.replay_data).read_text(encoding="utf-8"))
        replay = torch.tensor(payload["trainTokens"], dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(1)
    model.train()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        count = 0
        for inputs, labels in batch(train, args.batch_size, generator):
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            if args.first_token_weight > 1.0:
                losses = F.cross_entropy(
                    logits.view(-1, vocabulary), labels.view(-1), ignore_index=-100, reduction="none"
                ).view_as(labels)
                weights = torch.ones_like(labels, dtype=torch.float32)
                for row in range(labels.shape[0]):
                    answer = (labels[row] != -100).nonzero(as_tuple=False)
                    if len(answer) > 0:
                        weights[row, int(answer[0])] = args.first_token_weight
                mask = (labels != -100).float()
                loss = (losses * weights).sum() / mask.sum().clamp_min(1.0)
            else:
                loss = F.cross_entropy(logits.view(-1, vocabulary), labels.view(-1), ignore_index=-100)
            (loss / max(1, len(train) // args.batch_size)).backward()
            total += loss.item()
            count += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if replay is not None:
            starts = torch.randint(0, len(replay) - CONTEXT - 1, (16,), generator=generator).to(device)
            x = torch.stack([replay[start : start + CONTEXT] for start in starts])
            y = torch.stack([replay[start + 1 : start + CONTEXT + 1] for start in starts])
            replay_logits = model(x)
            replay_loss = F.cross_entropy(replay_logits.view(-1, vocabulary), y.view(-1))
            (args.replay_weight * replay_loss).backward()
        if args.rollout_weight > 0:
            rollout = rollout_loss(model, train, generator, device, vocabulary, args.rollout_size)
            (args.rollout_weight * rollout).backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"paso {step}: {total / max(1, count):.4f}", flush=True)

    model.eval()
    correct = 0
    tokens = 0
    total_tokens = 0
    exact = 0
    exact_total = 0
    with torch.no_grad():
        for row in validation:
            inputs = torch.tensor([row["input"]], dtype=torch.long, device=device)
            labels = torch.tensor(row["labels"], dtype=torch.long, device=device)
            logits = model(inputs)[0]
            mask = labels != -100
            predictions = logits[mask].argmax(dim=-1)
            targets = labels[mask]
            correct += int((predictions == targets).sum().item())
            tokens += int(mask.sum().item())
            total_tokens += len(labels)
            exact += int(torch.equal(predictions, targets))
            exact_total += 1
    result = {
        "checkpoint": args.checkpoint,
        "data": args.data,
        "steps": args.steps,
        "params": sum(p.numel() for p in model.parameters()),
        "tokenAccuracy": correct / max(1, tokens),
        "exactMatch": exact / max(1, exact_total),
        "validationTokens": tokens,
    }
    if args.save is not None:
        torch.save(
            {
                "model": model.state_dict(),
                "modelConfig": {
                    "model": args.model,
                    "blocks": args.blocks,
                    "hidden": args.hidden,
                    "heads": args.heads,
                    "variant": args.variant,
                },
            },
            args.save,
        )
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
