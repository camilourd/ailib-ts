# F61: clasificador de prosa técnica sin Markdown.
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


def clean(text: str) -> str:
    value = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    value = re.sub(r"`[^`]*`", " ", value)
    value = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"[*_>#|]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def chunks(text: str, minimum: int = 250) -> list[str]:
    parts = [clean(value) for value in re.split(r"\n\s*\n", text)]
    return [value for value in parts if len(value) >= minimum]


def sentences(text: str) -> list[str]:
    return [value.strip() for value in re.split(r"(?<=[.!?])\s+", text) if len(value.strip()) >= 60]


def narrative(text: str) -> list[str]:
    values = sentences(text)
    return [" ".join(values[index : index + 3]) for index in range(0, len(values) - 2, 2)]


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
    docs = sorted(Path("docs").rglob("*.md"))
    split = int(len(docs) * 0.8)
    technical_train = [value for path in docs[:split] for value in chunks(path.read_text(encoding="utf-8"))]
    technical_train += chunks((DATA / "corpora/tecnico-train.txt").read_text(encoding="utf-8"))
    technical_validation = [value for path in docs[split:] for value in chunks(path.read_text(encoding="utf-8"))]
    technical_validation += chunks((DATA / "corpora/tecnico-validation.txt").read_text(encoding="utf-8"))
    narrative_train = narrative((DATA / "corpora/narrativo-train.txt").read_text(encoding="utf-8"))
    narrative_train += narrative((DATA / "quijote-full.txt").read_text(encoding="latin-1"))
    narrative_validation = narrative((DATA / "corpora/narrativo-validation.txt").read_text(encoding="utf-8"))
    code_train = chunks((DATA / "corpora/codigo-train.txt").read_text(encoding="utf-8"), 100)
    code_validation = chunks((DATA / "corpora/codigo-validation.txt").read_text(encoding="utf-8"), 100)
    groups = [
        [(value, 0) for value in narrative_train],
        [(value, 1) for value in technical_train],
        [(value, 2) for value in code_train],
    ]
    balance = min(len(group) for group in groups)
    train = [row for group in groups for row in group[:balance]]
    print(f"balance {balance} por clase", flush=True)
    validation = (
        [(value, 0) for value in narrative_validation[:100]]
        + [(value, 1) for value in technical_validation[:100]]
        + [(value, 2) for value in code_validation[:100]]
    )
    train_x = torch.tensor([vector(value) for value, _ in train])
    train_y = torch.tensor([label for _, label in train])
    validation_x = torch.tensor([vector(value) for value, _ in validation])
    validation_y = torch.tensor([label for _, label in validation])
    model = nn.Linear(SIZE, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(500):
        loss = F.cross_entropy(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if epoch % 100 == 0:
            print(f"época {epoch}: {loss.item():.4f}", flush=True)
    with torch.no_grad():
        predictions = model(validation_x).argmax(dim=-1)
        accuracy = float((predictions == validation_y).float().mean())
        per_class = [float((predictions[validation_y == label] == label).float().mean()) for label in range(3)]
    result = {
        "accuracy": accuracy,
        "narrativo": per_class[0],
        "tecnico": per_class[1],
        "codigo": per_class[2],
        "train": len(train),
        "validation": len(validation),
        "technical_sources": len(docs[:split]),
    }
    torch.save({"model": model.state_dict(), "result": result}, DATA / "gpu/classifier-technical-prose.pt")
    (DATA / "gpu/classifier-technical-prose.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
