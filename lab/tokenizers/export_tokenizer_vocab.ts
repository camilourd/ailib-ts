// Exporta los bytes de cada token para decodificar generaciones desde Python.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";
import { UnigramTokenizer } from "../../src/data/unigram.ts";

const mixture = ["narrativo", "tecnico", "codigo"]
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");

const raw = new BPETokenizer();
raw.train(mixture, { vocabularySize: 2048 });
const tokens: Uint8Array[] = [];
const seen = new Set<string>();
for (let byte = 0; byte < 256; byte++) {
    tokens.push(Uint8Array.from([byte]));
    seen.add(String.fromCharCode(byte));
}
for (let id = 0; id < raw.vocabularySize; id++) {
    const text = raw.decode([id]);
    if (!text.includes("\uFFFD")) {
        const bytes = new TextEncoder().encode(text);
        const key = String.fromCharCode(...bytes);
        if (!seen.has(key)) {
            seen.add(key);
            tokens.push(bytes);
        }
    }
}
const bpe = new LosslessByteTokenizer(tokens.length);
for (const token of tokens) bpe.add(token);
writeFileSync(
    "data/tokenizer-f18-bpe-vocab.json",
    `${JSON.stringify(Array.from({ length: bpe.vocabularySize }, (_, id) => Buffer.from(bpe.decode([id])).toString("base64")))}\n`,
    "utf8",
);

const unigram = new UnigramTokenizer();
unigram.train(mixture, { vocabularySize: 2048, iterations: 2, minFrequency: 2 });
writeFileSync(
    "data/tokenizer-f18-unigram-vocab.json",
    `${JSON.stringify(Array.from({ length: unigram.vocabularySize }, (_, id) => Buffer.from(unigram.decode([id])).toString("base64")))}\n`,
    "utf8",
);
console.log("vocabularios exportados");
