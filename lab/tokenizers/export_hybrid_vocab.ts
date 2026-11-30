// Exporta bytes del tokenizer híbrido para decodificar generaciones.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const mixture = ["narrativo", "tecnico", "codigo"]
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const extras = [
    "des", "re", "in", "im", "pre", "sub", "inter", "trans", "anti",
    "auto", "co", "ex", "extra", "hiper", "micro", "multi", "post",
    "super", "ultra",
    "ando", "iendo", "ado", "ido", "amos", "emos", "imos", "aba", "ía",
    "ieron", "ió", "an", "en", "es", "as", "os",
    "a", "ante", "bajo", "cabe", "con", "contra", "de", "desde", "durante",
    "en", "entre", "hacia", "hasta", "mediante", "para", "por", "según",
    "sin", "so", "sobre", "tras", "versus", "vía",
].map((text) => new TextEncoder().encode(text));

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
for (const extra of extras) {
    const key = String.fromCharCode(...extra);
    if (!seen.has(key)) {
        seen.add(key);
        tokens.push(extra);
    }
}
const tokenizer = new LosslessByteTokenizer(tokens.length);
for (const token of tokens) tokenizer.add(token);
writeFileSync(
    "data/tokenizer-f18-bpe-hybrid-vocab.json",
    `${JSON.stringify(Array.from({ length: tokenizer.vocabularySize }, (_, id) => Buffer.from(tokenizer.decode([id])).toString("base64")))}\n`,
    "utf8",
);
console.log("hybrid vocab exported");
