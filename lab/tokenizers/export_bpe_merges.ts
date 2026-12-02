// Exporta merges BPE como bytes para que Python replique el mismo algoritmo.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";

const mixture = ["narrativo", "tecnico", "codigo"]
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const raw = new BPETokenizer();
raw.train(mixture, { vocabularySize: 2048 });
const tokenBytes: Uint8Array[] = Array.from({ length: 256 }, (_, byte) => Uint8Array.from([byte]));
const merges = raw.merges.map((merge) => {
    const left = tokenBytes[merge.left] as Uint8Array;
    const right = tokenBytes[merge.right] as Uint8Array;
    const token = new Uint8Array(left.length + right.length);
    token.set(left);
    token.set(right, left.length);
    tokenBytes.push(token);
    return {
        left: Buffer.from(left).toString("base64"),
        right: Buffer.from(right).toString("base64"),
        token: Buffer.from(token).toString("base64"),
    };
});
const seen = new Set<string>();
const vocab: string[] = [];
for (const bytes of tokenBytes) {
    const key = Buffer.from(bytes).toString("hex");
    if (!seen.has(key)) {
        seen.add(key);
        vocab.push(Buffer.from(bytes).toString("base64"));
    }
}
writeFileSync("data/tokenizer-f18-bpe-merges.json", `${JSON.stringify(merges)}\n`, "utf8");
writeFileSync("data/tokenizer-f18-bpe-vocab.json", `${JSON.stringify(vocab)}\n`, "utf8");
console.log(`tokens ${vocab.length}, merges ${merges.length}`);
