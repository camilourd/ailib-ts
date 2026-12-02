# F44.1: clasificador de dominio por n-gramas de caracteres.
import binascii
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path("data")
SIZE = 4096
DOMAINS = ["narrativo", "tecnico", "codigo"]


def passages(text: str, domain: str) -> list[str]:
    if domain == "codigo":
        lines = [line.strip() for line in text.splitlines() if 20 <= len(line.strip()) <= 300]
        return ["\n".join(lines[index : index + 3]) for index in range(0, len(lines) - 2, 3)]
    sentences = [value.strip() for value in re.split(r"(?<=[.!?])\s+", text) if len(value.strip()) >= 30]
    return [" ".join(sentences[index : index + 3]) for index in range(0, len(sentences) - 2, 2)]


def vector(text: str) -> list[float]:
    values = [0.0] * SIZE
    lowered = text.lower()
    for length in (3, 4, 5):
        for index in range(0, max(0, len(lowered) - length + 1)):
            gram = lowered[index : index + length]
            values[binascii.crc32(gram.encode("utf-8")) % SIZE] += 1.0
    total = sum(values)
    return [value / total for value in values] if total > 0 else values


def main() -> None:
    train = []
    validation = []
    for label, domain in enumerate(DOMAINS):
        train.extend((value, label) for value in passages((DATA / f"corpora/{domain}-train.txt").read_text(encoding="utf-8"), domain)[:1000])
        validation.extend((value, label) for value in passages((DATA / f"corpora/{domain}-validation.txt").read_text(encoding="utf-8"), domain)[:100])

    train_x = torch.tensor([vector(value) for value, _ in train])
    train_y = torch.tensor([label for _, label in train])
    validation_x = torch.tensor([vector(value) for value, _ in validation])
    validation_y = torch.tensor([label for _, label in validation])
    model = nn.Linear(SIZE, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(500):
        logits = model(train_x)
        loss = F.cross_entropy(logits, train_y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if epoch % 100 == 0:
            print(f"época {epoch}: {loss.item():.4f}", flush=True)
    with torch.no_grad():
        accuracy = float((model(validation_x).argmax(dim=-1) == validation_y).float().mean())
    result = {"train": len(train), "validation": len(validation), "accuracy": accuracy}
    torch.save({"model": model.state_dict(), "result": result}, DATA / "gpu/classifier-text-v2.pt")
    print(result)


if __name__ == "__main__":
    main()
