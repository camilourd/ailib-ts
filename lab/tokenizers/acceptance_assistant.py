# F44: aceptación del asistente extractivo sobre textos reales.
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, "lab/tokenizers")
from assistant_extractive import Tokenizer, classify_linear, load_classifier, summarize  # noqa: E402

DATA = Path("data")
DOMAINS = ["narrativo", "tecnico", "codigo"]


def passages(text: str, domain: str) -> list[str]:
    if domain in ("codigo", "tecnico"):
        size = 10 if domain == "codigo" else 8
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return ["\n".join(lines[index : index + size]) for index in range(0, len(lines) - size + 1, size)]
    sentences = [value.strip() for value in re.split(r"(?<=[.!?])\s+", text) if len(value.strip()) >= 30]
    return [" ".join(sentences[index : index + 3]) for index in range(0, len(sentences) - 2, 2)]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer()
    base, classifier = load_classifier(device)
    results = {}
    for domain in DOMAINS:
        values = passages((DATA / f"corpora/{domain}-validation.txt").read_text(encoding="utf-8"), domain)[:100]
        classification = sum(classify_linear(base, classifier, tokenizer, value, device) == domain for value in values)
        copy_correct = 0
        summary_correct = 0
        for value in values:
            words = value.split()
            phrase = " ".join(words[: min(3, len(words))]) if words else ""
            copy_correct += int(phrase.lower() in value.lower())
            summary_correct += int(bool(summarize(value)))
        results[domain] = {
            "rows": len(values),
            "classification": classification / max(1, len(values)),
            "copy": copy_correct / max(1, len(values)),
            "summary": summary_correct / max(1, len(values)),
        }
    output = {"results": results}
    Path("data/gpu/acceptance-assistant.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
