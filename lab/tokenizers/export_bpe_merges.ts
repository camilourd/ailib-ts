// Exporta merges BPE remapeados a los IDs del LosslessByteTokenizer.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";

const mixture = ["narrativo", "tecnico", "codigo"]
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const raw = new BPETokenizer();
raw.train(mixture, { vocabularySize: 2048 });

const tokens: Uint8Array[] = [];
const index = new Map<string, number>();
for (let byte = 0; byte < 256; byte++) {
    const bytes = Uint8Array.from([byte]);
    index.set(Buffer.from(bytes).toString("hex"), tokens.length);
    tokens.push(bytes);
}
for (let id = 0; id < raw.vocabularySize; id++) {
    const text = raw.decode([id]);
    if (!text.includes("\uFFFD")) {
        const bytes = new TextEncoder().encode(text);
        const key = Buffer.from(bytes).toString("hex");
        if (!index.has(key)) {
            index.set(key, tokens.length);
            tokens.push(bytes);
        }
    }
}
const mapped = raw.merges.map((merge) => ({
    left: index.get(Buffer.from(new TextEncoder().encode(raw.decode([merge.left]))).toString("hex")) ?? merge.left,
    right: index.get(Buffer.from(new TextEncoder().encode(raw.decode([merge.right]))).toString("hex")) ?? merge.right,
    token: index.get(Buffer.from(new TextEncoder().encode(raw.decode([merge.token]))).toString("hex")) ?? merge.token,
}));
writeFileSync("data/tokenizer-f18-bpe-merges.json", `${JSON.stringify(mapped)}\n`, "utf8");
writeFileSync("data/tokenizer-f18-bpe-vocab.json", `${JSON.stringify(tokens.map((token) => Buffer.from(token).toString("base64")))}\n`, "utf8");
console.log(`tokens ${tokens.length}, merges ${mapped.length}`);
