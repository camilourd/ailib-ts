# F42.1: clasificador lineal de dominio.
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_fair import TransformerLM

DATA = Path("data")


def main() -> None:
    device = torch.device("cuda")
    checkpoint = torch.load(DATA / "gpu/ckpt-classic15-f18.pt", map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    base = TransformerLM(vocabulary, 8, 1536, 384, 8, activation_checkpoint=False).to(device)
    base.load_state_dict(checkpoint["model"])
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    base.eval()
    rows = [
        row for row in json.loads((DATA / "assistant-bpe-train.json").read_text(encoding="utf-8"))["rows"]
        if row.get("task", "").startswith("Clasifica")
    ]
    labels = {"narrativo": 0, "tecnico": 1, "codigo": 2}
    classifier = nn.Linear(384, 3).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3)
    for epoch in range(100):
        total = 0.0
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            inputs = []
            targets = []
            for row in batch:
                index = next(i for i, label in enumerate(row["labels"]) if label != -100)
                inputs.append(row["input"][:index])
                targets.append(labels[row["answer"]])
            length = max(len(value) for value in inputs)
            tokens = torch.zeros((len(inputs), length), dtype=torch.long, device=device)
            for index, value in enumerate(inputs):
                tokens[index, : len(value)] = torch.tensor(value, device=device)
            with torch.no_grad():
                hidden = base.features(tokens).mean(dim=1)
            logits = classifier(hidden)
            loss = F.cross_entropy(logits, torch.tensor(targets, device=device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item()
        if epoch % 20 == 0:
            print(f"época {epoch}: {total / max(1, len(rows) // 16):.4f}", flush=True)
    torch.save({"classifier": classifier.state_dict()}, DATA / "gpu/classifier-domain.pt")
    print({"rows": len(rows)})


if __name__ == "__main__":
    main()
