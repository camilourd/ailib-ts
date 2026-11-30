# F18.5: generación libre del asistente SFT.
import argparse
import base64
import json
from pathlib import Path

import torch

from train_gpu_fair import CONTEXT, TransformerLM


def load_vocab(kind: str):
    path = f"data/tokenizer-f18-{kind}-vocab.json"
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [base64.b64decode(value) for value in raw]


def decode(tokens, vocab) -> str:
    data = b"".join(vocab[token] for token in tokens)
    return data.decode("utf-8", errors="replace")


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", choices=["bpe", "unigram", "hybrid"], required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--model", type=int, default=384)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=960)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--variant", choices=["classic", "modern"], default="modern")
    args = parser.parse_args()

    device = torch.device("cuda")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    model = TransformerLM(
        vocabulary, args.blocks, args.hidden, args.model, args.heads,
        norm_kind="rms" if args.variant == "modern" else "layer",
        ffn_kind="swiglu" if args.variant == "modern" else "relu",
        activation_checkpoint=True,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    vocab_name = "bpe-hybrid" if args.tokenizer == "hybrid" else args.tokenizer
    tokenizer = load_vocab(vocab_name)
    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))["rows"][: args.limit]
    results = []
    exact = 0
    for row in rows:
        prompt = []
        for token, label in zip(row["input"], row["labels"]):
            if label != -100:
                break
            prompt.append(token)
        sequence = list(prompt)
        with torch.no_grad():
            for _ in range(30):
                window = torch.tensor([sequence[-CONTEXT:]], dtype=torch.long, device=device)
                next_token = int(model(window)[0, -1].argmax().item())
                sequence.append(next_token)
                if "<|end|>" in decode(sequence[len(prompt) :], tokenizer):
                    break
        generated = sequence[len(prompt) :]
        text = decode(generated, tokenizer)
        if "<|end|>" in text:
            text = text.split("<|end|>")[0]
        reference = row.get("answer", "")
        matched = normalize(text) == normalize(reference)
        exact += int(matched)
        results.append({"promptTokens": len(prompt), "generated": text, "reference": reference, "exact": matched})
    summary = {
        "checkpoint": args.checkpoint,
        "rows": len(rows),
        "exact": exact / max(1, len(rows)),
        "examples": results,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print({"rows": len(rows), "exact": summary["exact"]})


if __name__ == "__main__":
    main()
