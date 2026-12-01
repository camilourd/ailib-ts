# F18.4: evalúa token accuracy y exact match de un SFT en un set dado.
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_fair import TransformerLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", type=int, default=384)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=960)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--variant", choices=["classic", "modern"], default="modern")
    args = parser.parse_args()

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
    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))["rows"]
    correct = 0
    tokens = 0
    exact = 0
    first_correct = 0
    by_task = {}
    with torch.no_grad():
        for row in rows:
            inputs = torch.tensor([row["input"]], dtype=torch.long, device=device)
            labels = torch.tensor(row["labels"], dtype=torch.long, device=device)
            logits = model(inputs)[0]
            mask = labels != -100
            predictions = logits[mask].argmax(dim=-1)
            targets = labels[mask]
            row_correct = int((predictions == targets).sum().item())
            row_tokens = int(mask.sum().item())
            row_exact = int(torch.equal(predictions, targets))
            correct += row_correct
            tokens += row_tokens
            exact += row_exact
            if len(targets) > 0:
                first_correct += int(predictions[0] == targets[0])
            task = row.get("task", "sin_tarea")
            entry = by_task.setdefault(task, {"correct": 0, "tokens": 0, "exact": 0, "rows": 0})
            entry["correct"] += row_correct
            entry["tokens"] += row_tokens
            entry["exact"] += row_exact
            entry["rows"] += 1
    for entry in by_task.values():
        entry["tokenAccuracy"] = entry["correct"] / max(1, entry["tokens"])
        entry["exactMatch"] = entry["exact"] / max(1, entry["rows"])
    result = {
        "checkpoint": args.checkpoint,
        "data": args.data,
        "rows": len(rows),
        "tokenAccuracy": correct / max(1, tokens),
        "exactMatch": exact / max(1, len(rows)),
        "firstTokenAccuracy": first_correct / max(1, len(rows)),
        "tokens": tokens,
        "byTask": by_task,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
