# F84: benchmark externo OOD con fuentes públicas.
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import torch

from assistant_extractive import find_phrase, route_text, summarize

DATA = Path("data")
WIKI = ["Arquitectura", "Economía", "Lingüística", "Astronomía", "Estadística", "Ingeniería civil", "Medicina interna", "Derecho administrativo"]
CODE = [
    "https://raw.githubusercontent.com/microsoft/vscode/main/src/vs/base/common/arrays.ts",
    "https://raw.githubusercontent.com/nodejs/node/main/lib/fs.js",
    "https://raw.githubusercontent.com/python/cpython/main/Lib/os.py",
]
NOVEL = "https://www.gutenberg.org/cache/epub/17073/pg17073.txt"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "ailib-lab/1.0 (research)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="ignore")


def wiki(titles: list[str]) -> str:
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "format": "json", "redirects": "1", "titles": "|".join(titles),
    })
    payload = json.loads(fetch(f"https://es.wikipedia.org/w/api.php?{query}"))
    return "\n".join(page.get("extract", "") for page in payload["query"]["pages"].values())


def sentences(text: str) -> list[str]:
    return [value.strip() for value in re.split(r"(?<=[.!?])\s+", text) if len(value.strip()) >= 40]


def passages(text: str, count: int) -> list[str]:
    values = sentences(text)
    return [" ".join(values[index : index + 3]) for index in range(0, len(values) - 2, 1)][:count]


def code_chunks(texts: list[str], count: int) -> list[str]:
    lines = []
    for text in texts:
        lines.extend(line.rstrip() for line in text.splitlines() if len(line.strip()) >= 20)
    return ["\n".join(lines[index : index + 10]) for index in range(0, len(lines) - 10, 10)][:count]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    technical = passages(wiki(WIKI), 100)
    narrative = passages(fetch(NOVEL), 100)
    code = code_chunks([fetch(url) for url in CODE], 100)
    rows = {"narrativo": narrative, "tecnico": technical, "codigo": code}
    labels = {"narrativo": "narrativo", "tecnico": "tecnico", "codigo": "codigo"}
    result = {}
    for name, values in rows.items():
        correct = 0
        copy = 0
        summary = 0
        for value in values:
            correct += int(route_text(value, device) == labels[name])
            copy += int(find_phrase(value, " ".join(value.split()[:3])) is not None)
            summary += int(bool(summarize(value)))
        result[name] = {
            "rows": len(values),
            "classification": correct / max(1, len(values)),
            "copy": copy / max(1, len(values)),
            "summary": summary / max(1, len(values)),
        }
    output = {"sources": {"narrative": NOVEL, "technical": WIKI, "code": CODE}, "results": result}
    (DATA / "gpu/external-benchmark.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
