# F42: asistente extractivo por CLI.
import argparse
import base64
import binascii
import json
import re
from pathlib import Path

import torch

from train_gpu_fair import TransformerLM
from train_span import SpanHead

DATA = Path("data")


class Tokenizer:
    def __init__(self, vocab_file: str = "tokenizer-f18-bpe-vocab.json") -> None:
        self.vocab = [base64.b64decode(value) for value in json.loads(
            (DATA / vocab_file).read_text(encoding="utf-8")
        )]
        self.byte_to_id = {value: index for index, value in enumerate(self.vocab)}
        self.max_length = max(len(value) for value in self.vocab)

    def encode(self, text: str) -> list[int]:
        data = text.encode("utf-8")
        tokens = []
        position = 0
        while position < len(data):
            matched = None
            for length in range(min(self.max_length, len(data) - position), 0, -1):
                candidate = data[position : position + length]
                if candidate in self.byte_to_id:
                    matched = candidate
                    break
            if matched is None:
                matched = data[position : position + 1]
            tokens.append(self.byte_to_id[matched])
            position += len(matched)
        return tokens

    def decode(self, tokens: list[int]) -> str:
        return b"".join(self.vocab[token] for token in tokens).decode("utf-8", errors="replace")

    def decode(self, tokens: list[int]) -> str:
        return b"".join(self.vocab[token] for token in tokens).decode("utf-8", errors="replace")


def base_from_state(state, device):
    vocabulary, model = state["embedding.weight"].shape
    blocks = 1 + max(int(key.split(".")[1]) for key in state if key.startswith("blocks."))
    modern = "blocks.0.ffn.w1.weight" in state
    hidden = state["blocks.0.ffn.w1.weight"].shape[0] if modern else state["blocks.0.ffn.0.weight"].shape[0]
    base = TransformerLM(
        vocabulary, blocks, hidden, model, 8, activation_checkpoint=False,
        norm_kind="rms" if modern else "layer",
        ffn_kind="swiglu" if modern else "relu",
    ).to(device)
    base.load_state_dict(state)
    base.eval()
    return base


def load_span(device):
    checkpoint = torch.load(DATA / "gpu/span-symbols-256.pt", map_location=device, weights_only=False)
    state = checkpoint["span"]
    base = base_from_state({key.removeprefix("base."): value for key, value in state.items() if key.startswith("base.")}, device)
    model = SpanHead(base).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_sft(device):
    checkpoint = torch.load(DATA / "gpu/sft20-classic15.pt", map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    model = TransformerLM(vocabulary, 8, 1536, 384, 8, activation_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def load_classifier(device):
    path = DATA / "gpu/classifier-symbols-256.pt"
    if not path.exists():
        path = DATA / "gpu/classifier-30m-modern-256.pt"
    if not path.exists():
        path = DATA / "gpu/classifier-30m-modern.pt"
    base_path = DATA / "gpu/ckpt-30m-modern-symbols-256.pt"
    if not base_path.exists():
        base_path = DATA / "gpu/ckpt-30m-modern-256.pt"
    if not base_path.exists():
        base_path = DATA / "gpu/ckpt-30m-modern-iso.pt"
    if not base_path.exists():
        base_path = DATA / "gpu/ckpt-classic15-500.pt"
    checkpoint = torch.load(base_path, map_location=device, weights_only=False)
    state = checkpoint["model"]
    base = base_from_state(state, device)
    classifier = torch.nn.Linear(state["embedding.weight"].shape[1], 3).to(device)
    if not path.exists():
        path = DATA / "gpu/classifier-domain.pt"
    classifier.load_state_dict(torch.load(path, map_location=device, weights_only=False)["classifier"])
    classifier.load_state_dict(torch.load(path, map_location=device, weights_only=False)["classifier"])
    classifier.eval()
    return base, classifier


def clean_prose(text: str) -> str:
    value = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    value = re.sub(r"`[^`]*`", " ", value)
    value = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"[*_>#|]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def classify_prose(text: str, device) -> str:
    values = [0.0] * 4096
    lowered = clean_prose(text).lower()
    for length in (3, 4, 5):
        for index in range(0, max(0, len(lowered) - length + 1)):
            gram = lowered[index : index + length]
            values[binascii.crc32(gram.encode("utf-8")) % 4096] += 1.0
    total = sum(values)
    vector = torch.tensor([[value / total if total else 0.0 for value in values]], device=device)
    if len(text.split()) <= 40 and (DATA / "gpu/classifier-short.pt").exists():
        model = torch.nn.Linear(4096, 2).to(device)
        model.load_state_dict(torch.load(DATA / "gpu/classifier-short.pt", map_location=device, weights_only=False)["model"])
        model.eval()
        with torch.no_grad():
            return ["narrativo", "tecnico"][int(model(vector).argmax())]
    model = torch.nn.Linear(4096, 3).to(device)
    model.load_state_dict(torch.load(DATA / "gpu/classifier-technical-prose.pt", map_location=device, weights_only=False)["model"])
    model.eval()
    with torch.no_grad():
        return ["narrativo", "tecnico", "codigo"][int(model(vector).argmax())]


def route_text(text: str, device=None) -> str:
    lowered = text.lower()
    code_hits = sum(marker in lowered for marker in [
        "def ", "return ", "const ", "let ", "function ", "class ", "import ", "=>", "};", "});",
        "assert.", "tensor.", "math.", "new ", ";",
    ])
    markdown_hits = sum(marker in lowered for marker in [
        "## ", "**", "```", "- ", "> ", "[](", "|", "`",
    ])
    if code_hits >= 2 and code_hits >= markdown_hits:
        return "codigo"
    if markdown_hits >= 2:
        return "tecnico"
    return classify_prose(text, device) if device is not None else "narrativo"


def classify_text(text: str, device) -> str:
    values = [0.0] * 4096
    lowered = text.lower()
    for length in (3, 4, 5):
        for index in range(0, max(0, len(lowered) - length + 1)):
            gram = lowered[index : index + length]
            values[binascii.crc32(gram.encode("utf-8")) % 4096] += 1.0
    total = sum(values)
    vector = torch.tensor([[value / total if total else 0.0 for value in values]], device=device)
    model = torch.nn.Linear(4096, 3).to(device)
    model.load_state_dict(torch.load(DATA / "gpu/classifier-text-v2.pt", map_location=device, weights_only=False)["model"])
    model.eval()
    with torch.no_grad():
        return ["narrativo", "tecnico", "codigo"][int(model(vector).argmax())]


def classify_linear(base, classifier, tokenizer, passage: str, device) -> str:
    text = passage.lower()
    code_markers = ["def ", "return ", "function ", "class ", "{", "}", "const ", "import ", "=>"]
    if any(marker in text for marker in code_markers):
        return "codigo"
    technical = [
        "fotosíntesis", "célula", "energía", "molécula", "sistema", "algoritmo",
        "proteína", "átomo", "electricidad", "software", "datos", "red",
    ]
    if any(re.search(rf"\b{re.escape(word)}\b", text) for word in technical):
        return "tecnico"
    return "narrativo"


def classify(model, tokenizer, passage: str, device) -> str:
    prompt = (
        "<|system|>Eres un asistente breve y literal."
        "<|user|>Clasifica el dominio: narrativo, técnico o código.\n"
        f"{passage}<|assistant|>"
    )
    prompt_ids = tokenizer.encode(prompt)
    best_label = "desconocido"
    best_score = -1e9
    with torch.no_grad():
        for label in ["narrativo", "tecnico", "codigo"]:
            answer_ids = tokenizer.encode(f"{label}<|end|>")
            sequence = prompt_ids + answer_ids
            logits = model(torch.tensor([sequence], dtype=torch.long, device=device))[0]
            score = 0.0
            for offset, token in enumerate(answer_ids):
                position = len(prompt_ids) + offset - 1
                score += float(torch.log_softmax(logits[position], dim=-1)[token])
            if score > best_score:
                best_score = score
                best_label = label
    return best_label


def find_phrase(passage: str, phrase: str):
    """Busca la frase tolerando saltos de línea e indentación; devuelve el texto original."""
    if not phrase.strip():
        return None
    pattern = r"\s+".join(re.escape(part) for part in phrase.split())
    return re.search(pattern, passage, flags=re.IGNORECASE)


def copy_span(model, tokenizer, passage: str, phrase: str, device) -> dict:
    match = find_phrase(passage, phrase)
    if match is not None:
        return {
            "span": match.group(0),
            "start": match.start(),
            "end": match.end(),
            "confidence": 0.99,
        }
    question = f"Copia exactamente este fragmento: «{phrase}»\n"
    question_ids = tokenizer.encode(question)
    passage_ids = tokenizer.encode(passage)
    sequence = question_ids + passage_ids
    inputs = torch.tensor([sequence], dtype=torch.long, device=device)
    with torch.no_grad():
        hidden = model.base.features(inputs)
        start = model.start(hidden).squeeze(-1).squeeze(0)
        end = model.end(hidden).squeeze(-1).squeeze(0)
        for position in range(len(question_ids)):
            start[position] = -1e9
            end[position] = -1e9
        start_index = int(start.argmax())
        end_index = int(end.argmax()) + 1
    return {
        "span": tokenizer.decode(sequence[start_index:end_index]),
        "start": start_index,
        "end": end_index,
        "confidence": 0.4,
    }


def summarize(passage: str) -> str:
    sentence = re.split(r"(?<=[.!?])\s+", passage.strip())[0]
    return sentence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["clasificar", "copiar", "resumir"], required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--phrase", default="")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer("tokenizer-symbols-vocab.json")
    if args.task == "clasificar":
        answer = route_text(args.text, device)
        print(json.dumps({"task": "clasificar", "answer": answer}, ensure_ascii=False))
    elif args.task == "copiar":
        model = load_span(device)
        print(json.dumps({"task": "copiar", **copy_span(model, tokenizer, args.text, args.phrase, device)}, ensure_ascii=False))
    else:
        print(json.dumps({"task": "resumir", "answer": summarize(args.text)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
