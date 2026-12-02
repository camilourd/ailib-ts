# F42: asistente extractivo por CLI.
import argparse
import base64
import json
import re
from pathlib import Path

import torch

from train_gpu_fair import TransformerLM
from train_span import SpanHead

DATA = Path("data")


class Tokenizer:
    def __init__(self) -> None:
        self.merges = json.loads((DATA / "tokenizer-f18-bpe-merges.json").read_text(encoding="utf-8"))
        self.vocab = [base64.b64decode(value) for value in json.loads(
            (DATA / "tokenizer-f18-bpe-vocab.json").read_text(encoding="utf-8")
        )]

    def encode(self, text: str) -> list[int]:
        sequence = list(text.encode("utf-8"))
        for merge in self.merges:
            left, right, token = merge["left"], merge["right"], merge["token"]
            merged = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                    merged.append(token)
                    index += 2
                else:
                    merged.append(sequence[index])
                    index += 1
            sequence = merged
        return sequence

    def decode(self, tokens: list[int]) -> str:
        return b"".join(self.vocab[token] for token in tokens).decode("utf-8", errors="replace")


def load_span(device):
    checkpoint = torch.load(DATA / "gpu/span-joint-20.pt", map_location=device, weights_only=False)
    state = checkpoint["span"]
    vocabulary = state["base.embedding.weight"].shape[0]
    base = TransformerLM(vocabulary, 8, 1536, 384, 8, activation_checkpoint=False).to(device)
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
    checkpoint = torch.load(DATA / "gpu/ckpt-classic15-f18.pt", map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    base = TransformerLM(vocabulary, 8, 1536, 384, 8, activation_checkpoint=False).to(device)
    base.load_state_dict(checkpoint["model"])
    base.eval()
    classifier = torch.nn.Linear(384, 3).to(device)
    classifier.load_state_dict(torch.load(DATA / "gpu/classifier-domain.pt", map_location=device, weights_only=False)["classifier"])
    classifier.eval()
    return base, classifier


def classify_linear(base, classifier, tokenizer, passage: str, device) -> str:
    prompt = (
        "<|system|>Eres un asistente breve y literal."
        "<|user|>Clasifica el dominio: narrativo, técnico o código.\n"
        f"{passage}<|assistant|>"
    )
    tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        hidden = base.features(tokens).mean(dim=1)
    return ["narrativo", "tecnico", "codigo"][int(classifier(hidden).argmax())]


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


def copy_span(model, tokenizer, passage: str, phrase: str, device) -> dict:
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
    tokenizer = Tokenizer()
    if args.task == "clasificar":
        base, classifier = load_classifier(device)
        answer = classify_linear(base, classifier, tokenizer, args.text, device)
        print(json.dumps({"task": "clasificar", "answer": answer}, ensure_ascii=False))
    elif args.task == "copiar":
        model = load_span(device)
        print(json.dumps({"task": "copiar", **copy_span(model, tokenizer, args.text, args.phrase, device)}, ensure_ascii=False))
    else:
        print(json.dumps({"task": "resumir", "answer": summarize(args.text)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
