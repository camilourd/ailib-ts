# F63: generalización a subdominios técnicos reales (Wikipedia es).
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
WIKI = {
    "biologia": ["Biología", "Célula", "Fotosíntesis", "Genética", "Evolución", "ADN", "Proteína", "Ecosistema"],
    "medicina": ["Medicina", "Enfermedad", "Vacuna", "Antibiótico", "Diabetes", "Cáncer", "Cirugía", "Sistema inmunitario"],
    "derecho": ["Derecho", "Constitución", "Contrato", "Derecho penal", "Derecho civil", "Jurisprudencia", "Propiedad", "Ley"],
    "ingenieria": ["Ingeniería", "Mecánica", "Electricidad", "Termodinámica", "Robótica", "Material", "Estructura", "Máquina"],
}


def fetch(titles: list[str]) -> str:
    query = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "format": "json",
        "redirects": "1",
        "titles": "|".join(titles),
    })
    request = urllib.request.Request(
        f"https://es.wikipedia.org/w/api.php?{query}",
        headers={"User-Agent": "ailib-lab/1.0 (research)"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return "\n".join(page.get("extract", "") for page in payload["query"]["pages"].values())


def clean(text: str) -> str:
    value = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    value = re.sub(r"`[^`]*`", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"[*_>#|]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def passages(text: str, minimum: int = 100) -> list[str]:
    sentences = [value.strip() for value in re.split(r"(?<=[.!?])\s+", clean(text)) if len(value.strip()) >= 60]
    result = []
    for index in range(0, len(sentences) - 2, 2):
        value = " ".join(sentences[index : index + 3])
        if len(value) >= minimum:
            result.append(value)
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


def accuracy(model, values):
    x = torch.tensor([vector(value) for value in values])
    with torch.no_grad():
        return float((model(x).argmax(dim=-1) == 1).float().mean())


def main() -> None:
    data = {}
    for domain, titles in WIKI.items():
        text = fetch(titles)
        data[domain] = passages(text)
        print(domain, len(data[domain]), flush=True)
    data["software"] = [
        value
        for path in sorted(Path("docs").rglob("*.md"))
        for value in passages(path.read_text(encoding="utf-8", errors="ignore"))
    ] + passages((DATA / "corpora/tecnico-train.txt").read_text(encoding="utf-8"))
    data["narrativo"] = passages((DATA / "quijote-full.txt").read_text(encoding="latin-1"))[:800]
    data["narrativo"] += passages((DATA / "corpora/narrativo-train.txt").read_text(encoding="utf-8"))

    narrative = [(value, 0) for value in data["narrativo"][:1500]]
    software = [(value, 1) for value in data["software"][:1500]]
    software_only = train(software + narrative)
    mixed = [(value, 1) for domain in WIKI for value in data[domain]]
    mixed = mixed[:1500] + software
    mixed_model = train(mixed + narrative)

    result = {"counts": {key: len(value) for key, value in data.items()}, "software_only": {}, "mixed": {}}
    result["train_software"] = accuracy(software_only, [value for value, _ in software[:200]])
    result["train_mixed"] = accuracy(mixed_model, [value for value, _ in mixed[:200]])
    for domain in WIKI:
        values = data[domain][:200]
        result["software_only"][domain] = accuracy(software_only, values)
        result["mixed"][domain] = accuracy(mixed_model, values)
    (DATA / "gpu/subdomain-classifier.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
