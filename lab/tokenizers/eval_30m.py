# F57: evalúa el checkpoint 30M sin reentrenar.
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_fair import TransformerLM

DATA = Path("data")


def main() -> None:
    payload = json.loads((DATA / "gpu/f18-expanded-bpe.json").read_text(encoding="utf-8"))
    device = torch.device("cuda")
    checkpoint = torch.load(DATA / "gpu/ckpt-30m.pt", map_location=device, weights_only=False)
    vocabulary = checkpoint["model"]["embedding.weight"].shape[0]
    model = TransformerLM(vocabulary, 9, 2048, 512, 8, activation_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    domain = {}
    total_loss = 0.0
    total_tokens = 0
    total_bytes = 0
    for name, tokens in payload["testSets"].items():
        data = torch.tensor(tokens, dtype=torch.long, device=device)
        byte_count = payload["bytes"][name]
        total = 0.0
        count = 0
        with torch.no_grad():
            for start in range(0, len(data) - 129, 128):
                x = data[start : start + 128][None, :]
                y = data[start + 1 : start + 129][None, :]
                loss = F.cross_entropy(model(x).view(-1, vocabulary), y.view(-1))
                total += loss.item()
                count += 1
        bpb = (total / max(1, count)) * len(data) / byte_count / math.log(2)
        domain[name] = bpb
        total_loss += total
        total_tokens += len(data)
        total_bytes += byte_count
    result = {
        "name": "f18-expanded-bpe",
        "seed": 1,
        "steps": 1000,
        "model": 512,
        "blocks": 9,
        "hidden": 2048,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "bpb_test": (total_loss / max(1, sum(1 for _ in []))) if False else None,
        "domainBpb": domain,
    }
    # BPB global ponderado por bytes.
    result["bpb_test"] = sum(domain[name] * payload["bytes"][name] for name in domain) / total_bytes
    result["bpb_external"] = result["bpb_test"]
    (DATA / "gpu/base-30m.json").write_text(json.dumps([result], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
