// F48: tokenizer de código con símbolos y comparación de compresión.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const symbols = [
    "```", "## ", "**", "- ", "> ", "[]", "()", "{}", "=>", "->", "!=", "==", "===", "//", "/*", "*/",
    "&&", "||", ";", "    ", "\n\n", "def ", "return ", "const ", "let ", "function ", "class ", "import ",
];
const mixture = ["narrativo", "tecnico", "codigo"]
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");

function build(extras: string[]): LosslessByteTokenizer {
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
        const bytes = new TextEncoder().encode(extra);
        const key = String.fromCharCode(...bytes);
        if (!seen.has(key)) {
            seen.add(key);
            tokens.push(bytes);
        }
    }
    const tokenizer = new LosslessByteTokenizer(tokens.length);
    for (const token of tokens) tokenizer.add(token);
    return tokenizer;
}

const base = build([]);
const code = build(symbols);
const datasets = {
    codigo: readFileSync("data/corpora/codigo-validation.txt", "utf8"),
    tecnico: readFileSync("data/corpora/tecnico-validation.txt", "utf8"),
    narrativo: readFileSync("data/corpora/narrativo-validation.txt", "utf8"),
};
const stats: Record<string, { bpe: number; code: number; chars: number; ratio: number }> = {};
for (const [name, text] of Object.entries(datasets)) {
    const bpe = base.encode(text).length;
    const codeTokens = code.encode(text).length;
    stats[name] = { bpe, code: codeTokens, chars: text.length, ratio: codeTokens / bpe };
}
writeFileSync("data/tokenizer-code-symbols.json", `${JSON.stringify(stats, null, 2)}\n`, "utf8");

const trainTokens: number[] = [];
const testSets: Record<string, number[]> = {};
const validationSets: Record<string, number[]> = {};
const bytes: Record<string, number> = {};
for (const domain of ["narrativo", "tecnico", "codigo"]) {
    const train = readFileSync(`data/corpora/${domain}-train.txt`, "utf8");
    const validation = readFileSync(`data/corpora/${domain}-validation.txt`, "utf8");
    const test = readFileSync(`data/corpora/${domain}-test.txt`, "utf8");
    trainTokens.push(...code.encode(train));
    validationSets[domain] = code.encode(validation);
    testSets[domain] = code.encode(test);
    bytes[domain] = Buffer.byteLength(test);
}
bytes.test = bytes.narrativo as number;
bytes.external = bytes.narrativo as number;
writeFileSync(
    "data/gpu/f18-mixture-bpe-symbols.json",
    `${JSON.stringify({
        name: "f18-mixture-bpe-symbols",
        vocabulary: code.vocabularySize,
        exact: true,
        trainTokens,
        testTokens: testSets.narrativo,
        externalTokens: validationSets.narrativo,
        testSets,
        validationSets,
        bytes,
    })}\n`,
    "utf8",
);
console.log(stats, "vocab", code.vocabularySize);
