# F62: efecto de estratificar por longitud en técnico vs narrativo.
import binascii
import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path("data")
SIZE = 4096
BINS = [(30, 100), (100, 250), (250, 600)]


def clean(text: str) -> str:
    value = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    value = re.sub(r"`[^`]*`", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"[*_>#|]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def sentences(text: str) -> list[str]:
    return [value.strip() for value in re.split(r"(?<=[.!?])\s+", text) if len(value.strip()) >= 40]


def windows(text: str, low: int, high: int) -> list[str]:
    values = sentences(clean(text))
    result = []
    for start in range(len(values)):
        words = 0
        for end in range(start, len(values)):
            words += len(values[end].split())
            if low <= words <= high:
                result.append(" ".join(values[start : end + 1]))
                break
            if words > high:
                break
    return result


def rows_for(files: list[Path], label: int, bins=BINS) -> list[tuple[str, int, int]]:
    result = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for index, (low, high) in enumerate(bins):
            for value in windows(text, low, high):
                result.append((value, label, index))
                if len(result) >= 1500:
                    return result
    return result


def vector(text: str) -> list[float]:
    values = [0.0] * SIZE
    lowered = text.lower()
    for length in (3, 4, 5):
        for index in range(0, max(0, len(lowered) - length + 1)):
            gram = lowered[index : index + length]
            values[binascii.crc32(gram.encode("utf-8")) % SIZE] += 1.0
    total = sum(values)
    return [value / total for value in values] if total > 0 else values


def train_model(train, epochs=500):
    x = torch.tensor([vector(value) for value, _, _ in train])
    y = torch.tensor([label for _, label, _ in train])
    model = nn.Linear(SIZE, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return model


def evaluate(model, rows):
    result = {}
    for label, name in [(0, "narrativo"), (1, "tecnico")]:
        for index, (low, high) in enumerate(BINS):
            values = [value for value, target, bin_index in rows if target == label and bin_index == index]
            if not values:
                continue
            x = torch.tensor([vector(value) for value in values])
            with torch.no_grad():
                accuracy = float((model(x).argmax(dim=-1) == label).float().mean())
            result[f"{name}-{low}-{high}"] = {"rows": len(values), "accuracy": accuracy}
    return result


def main() -> None:
    docs = sorted(Path("docs").rglob("*.md"))
    split = int(len(docs) * 0.8)
    technical_train = docs[:split] + [DATA / "corpora/tecnico-train.txt"]
    technical_validation = docs[split:] + [DATA / "corpora/tecnico-validation.txt"]
    narrative_train = [DATA / "quijote-full.txt", DATA / "corpora/narrativo-train.txt"]
    narrative_validation = [DATA / "corpora/narrativo-validation.txt"]

    technical = rows_for(technical_train, 1)
    narrative = rows_for(narrative_train, 0)
    validation = rows_for(technical_validation, 1) + rows_for(narrative_validation, 0)

    long_technical = [row for row in technical if row[2] == 2]
    long_narrative = [row for row in narrative if row[2] == 2]
    long_index = 2
    while long_index > 0 and (not long_technical or not long_narrative):
        long_index -= 1
        long_technical = [row for row in technical if row[2] == long_index]
        long_narrative = [row for row in narrative if row[2] == long_index]
    print(f"long bin {long_index}: technical {len(long_technical)}, narrative {len(long_narrative)}", flush=True)
    balance = min(len(long_technical), len(long_narrative))
    long_only = long_technical[:balance] + long_narrative[:balance]

    by_bin = []
    for index in range(len(BINS)):
        tech = [row for row in technical if row[2] == index]
        nar = [row for row in narrative if row[2] == index]
        count = min(len(tech), len(nar))
        by_bin.extend(tech[:count] + nar[:count])

    result = {
        "counts": {"technical": len(technical), "narrative": len(narrative), "validation": len(validation)},
        "long_only": evaluate(train_model(long_only), validation),
        "stratified": evaluate(train_model(by_bin), validation),
    }
    (DATA / "gpu/length-classifier.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
