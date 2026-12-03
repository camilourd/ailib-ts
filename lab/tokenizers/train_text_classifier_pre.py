# F47: clasificador con preprocesado de símbolos Markdown/código.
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


def preprocess(text: str) -> str:
    value = text
    value = value.replace("```", " CODEBLOCK ")
    value = value.replace("**", " BOLD ")
    value = value.replace("`", " CODE ")
    value = re.sub(r"^#{1,6}\s*", " HEADING ", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*[-*]\s+", " BULLET ", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*>\s*", " QUOTE ", value, flags=re.MULTILINE)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r" LINK \1 ", value)
    value = re.sub(r"^ {4}", " INDENT ", value, flags=re.MULTILINE)
    for operator in ["=>", "===", "!==", "!=", "==", "//", "/*", "*/", "&&", "||", "->"]:
        value = value.replace(operator, f" OP_{operator} ")
    return value


def files(directory: str, extension: str) -> list[Path]:
    return [path for path in Path(directory).rglob(f"*{extension}") if path.is_file()]


def chunks(text: str, size: int) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return ["\n".join(lines[index : index + size]) for index in range(0, len(lines) - size + 1, size)]


def narrative(text: str) -> list[str]:
    sentences = [value.strip() for value in re.split(r"(?<=[.!?])\s+", text) if len(value.strip()) >= 30]
    return [" ".join(sentences[index : index + 3]) for index in range(0, len(sentences) - 2, 2)]


def vector(text: str) -> list[float]:
    values = [0.0] * SIZE
    lowered = preprocess(text).lower()
    for length in (3, 4, 5):
        for index in range(0, max(0, len(lowered) - length + 1)):
            gram = lowered[index : index + length]
            values[binascii.crc32(gram.encode("utf-8")) % SIZE] += 1.0
    total = sum(values)
    return [value / total for value in values] if total > 0 else values


def main() -> None:
    docs = [value for path in files("docs", ".md") for value in chunks(path.read_text(encoding="utf-8"), 8) if len(value) >= 200]
    code = [
        value
        for path in [*files("src", ".ts"), *files("lab", ".ts")]
        for value in chunks(path.read_text(encoding="utf-8"), 10)
        if len(value) >= 200
    ]
    docs += chunks((DATA / "corpora/tecnico-train.txt").read_text(encoding="utf-8"), 8)
    code += chunks((DATA / "corpora/codigo-train.txt").read_text(encoding="utf-8"), 10)
    narrative_train = narrative((DATA / "corpora/narrativo-train.txt").read_text(encoding="utf-8"))
    technical_validation = chunks((DATA / "corpora/tecnico-validation.txt").read_text(encoding="utf-8"), 8)
    code_validation = chunks((DATA / "corpora/codigo-validation.txt").read_text(encoding="utf-8"), 10)
    narrative_validation = narrative((DATA / "corpora/narrativo-validation.txt").read_text(encoding="utf-8"))
    train = [(value, 0) for value in narrative_train[:1000]] + [(value, 1) for value in docs[:1000]] + [(value, 2) for value in code[:1000]]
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
    }
    torch.save({"model": model.state_dict(), "result": result}, DATA / "gpu/classifier-pre-v2.pt")
    print(result)


if __name__ == "__main__":
    main()
