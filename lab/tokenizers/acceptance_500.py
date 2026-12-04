# F70: aceptación 500 con test, incluido técnico sin Markdown.
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, "lab/tokenizers")
from assistant_extractive import clean_prose, find_phrase, route_text, summarize  # noqa: E402

DATA = Path("data")
DOMAINS = ["narrativo", "tecnico", "codigo"]


def chunks(text: str, size: int) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return ["\n".join(lines[index : index + size]) for index in range(0, len(lines) - size + 1, size)]


def narrative(text: str) -> list[str]:
    sentences = [value.strip() for value in re.split(r"(?<=[.!?])\s+", text) if len(value.strip()) >= 30]
    return [" ".join(sentences[index : index + 3]) for index in range(0, len(sentences) - 2, 1)]


def take(values: list[str], count: int) -> list[str]:
    if not values:
        return []
    return [values[index % len(values)] for index in range(count)]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    narrative_values = narrative((DATA / "corpora/narrativo-test.txt").read_text(encoding="utf-8"))
    narrative_values += narrative((DATA / "corpora/narrativo-validation.txt").read_text(encoding="utf-8"))
    technical_values = chunks((DATA / "corpora/tecnico-test.txt").read_text(encoding="utf-8"), 8)
    technical_plain = [clean_prose(value) for value in technical_values]
    technical_plain = [value for value in technical_plain if len(value) >= 100]
    code_values = chunks((DATA / "corpora/codigo-test.txt").read_text(encoding="utf-8"), 10)

    rows = {
        "narrativo": take(narrative_values, 100),
        "tecnico": take(technical_values, 100),
        "tecnico-plano": take(technical_plain, 100),
        "codigo": take(code_values, 100),
    }
    labels = {"narrativo": "narrativo", "tecnico": "tecnico", "tecnico-plano": "tecnico", "codigo": "codigo"}
    results = {}
    for name, values in rows.items():
        correct = 0
        copy = 0
        summary = 0
        for value in values:
            correct += int(route_text(value, device) == labels[name])
            phrase = " ".join(value.split()[:3])
            copy += int(find_phrase(value, phrase) is not None)
            summary += int(bool(summarize(value)))
        results[name] = {
            "rows": len(values),
            "classification": correct / max(1, len(values)),
            "copy": copy / max(1, len(values)),
            "summary": summary / max(1, len(values)),
        }
    copy_rows = [value for values in rows.values() for value in values][:100]
    copy_correct = sum(find_phrase(value, " ".join(value.split()[:3])) is not None for value in copy_rows)
    output = {"classification": results, "copy100": copy_correct / max(1, len(copy_rows)), "rows": sum(len(v) for v in rows.values()) + len(copy_rows)}
    (DATA / "gpu/acceptance-500.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
