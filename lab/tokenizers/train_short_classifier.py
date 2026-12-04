# F64: clasificador para snippets técnicos cortos.
import binascii
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path("data")
SIZE = 4096
PAGES = [
    "Biología", "Célula", "Fotosíntesis", "Genética", "Evolución", "ADN", "Proteína", "Ecosistema",
    "Medicina", "Enfermedad", "Vacuna", "Antibiótico", "Diabetes", "Cáncer", "Cirugía", "Sistema inmunitario",
    "Derecho", "Contrato", "Derecho penal", "Derecho civil", "Jurisprudencia", "Propiedad", "Ley",
    "Ingeniería", "Mecánica", "Electricidad", "Termodinámica", "Robótica", "Material", "Estructura", "Máquina",
]


def fetch(titles: list[str]) -> str:
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "format": "json", "redirects": "1", "titles": "|".join(titles),
    })
    request = urllib.request.Request(
        f"https://es.wikipedia.org/w/api.php?{query}",
        headers={"User-Agent": "ailib-lab/1.0 (research)"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return "\n".join(page.get("extract", "") for page in payload["query"]["pages"].values())


def clean(text: str) -> str:
    value = re.sub(r"`[^`]*`", " ", text)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"[*_>#|]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def snippets(text: str, low: int = 10, high: int = 40) -> list[str]:
    values = re.split(r"(?<=[.!?])\s+", clean(text))
    result = []
    for value in values:
        words = len(value.split())
        if low <= words <= high:
            result.append(value.strip())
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


def train(rows):
    x = torch.tensor([vector(value) for value, _ in rows])
    y = torch.tensor([label for _, label in rows])
    model = nn.Linear(SIZE, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(500):
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return model


def accuracy(model, rows):
    if not rows:
        return None
    x = torch.tensor([vector(value) for value, _ in rows])
    y = torch.tensor([label for _, label in rows])
    with torch.no_grad():
        return float((model(x).argmax(dim=-1) == y).float().mean())


def main() -> None:
    technical = []
    for start in range(0, len(PAGES), 8):
        technical.extend(snippets(fetch(PAGES[start : start + 8])))
        print(f"wiki {start}: {len(technical)}", flush=True)
    technical += snippets((DATA / "corpora/tecnico-train.txt").read_text(encoding="utf-8"))
    narrative = snippets((DATA / "quijote-full.txt").read_text(encoding="latin-1"))
    narrative += snippets((DATA / "corpora/narrativo-train.txt").read_text(encoding="utf-8"))
    split = int(len(technical) * 0.8)
    validation = [(value, 1) for value in technical[split:]]
    train_rows = [(value, 1) for value in technical[:split]]
    narrative_split = int(len(narrative) * 0.8)
    validation += [(value, 0) for value in narrative[narrative_split:]]
    train_rows += [(value, 0) for value in narrative[:narrative_split]]
    balance = min(sum(label == 0 for _, label in train_rows), sum(label == 1 for _, label in train_rows))
    train_rows = (
        [row for row in train_rows if row[1] == 0][:balance]
        + [row for row in train_rows if row[1] == 1][:balance]
    )
    short_model = train(train_rows)
    long_model = torch.nn.Linear(SIZE, 3)
    long_model.load_state_dict(torch.load(DATA / "gpu/classifier-technical-prose.pt", map_location="cpu", weights_only=False)["model"])
    long_model.eval()
    samples = [
        "La fotosíntesis convierte la luz solar en energía química. Ocurre en los cloroplastos.",
        "El hidalgo vivía en un lugar de la Mancha. Tenía un caballo flaco.",
        "Un contrato es un acuerdo de voluntades. Produce obligaciones.",
        "def suma(a, b): return a + b.",
    ]
    predictions = {
        "short": [int(short_model(torch.tensor([vector(value)])).argmax()) for value in samples],
        "long": [int(long_model(torch.tensor([vector(value)])).argmax()) for value in samples],
    }
    result = {
        "counts": {"technical": len(technical), "narrative": len(narrative), "train": len(train_rows), "validation": len(validation)},
        "short": {
            "accuracy": accuracy(short_model, validation),
            "tecnico": accuracy(short_model, [row for row in validation if row[1] == 1]),
            "narrativo": accuracy(short_model, [row for row in validation if row[1] == 0]),
        },
        "long": {
            "accuracy": accuracy(long_model, validation),
            "tecnico": accuracy(long_model, [row for row in validation if row[1] == 1]),
            "narrativo": accuracy(long_model, [row for row in validation if row[1] == 0]),
        },
        "predictions": predictions,
    }
    torch.save({"model": short_model.state_dict()}, DATA / "gpu/classifier-short.pt")
    (DATA / "gpu/classifier-short.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
