// F80: exporta vocabulario byte-level del tokenizer de símbolos.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const symbols = ["```", "## ", "**", "- ", "> ", "[]", "()", "{}", "=>", "->", "!=", "==", "===", "//", "/*", "*/", "&&", "||", ";", "    ", "\n\n", "def ", "return ", "const ", "let ", "function ", "class ", "import "];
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
for (const extra of symbols) {
    const bytes = new TextEncoder().encode(extra);
    const key = String.fromCharCode(...bytes);
    if (!seen.has(key)) {
        seen.add(key);
        tokens.push(bytes);
    }
}
const tokenizer = new LosslessByteTokenizer(tokens.length);
for (const token of tokens) tokenizer.add(token);
writeFileSync("data/tokenizer-symbols-vocab.json", `${JSON.stringify(tokens.map((token) => Buffer.from(token).toString("base64")))}\n`, "utf8");
console.log("symbols", tokenizer.vocabularySize);
