// F28: currículum de copia escalado a 5.000 ejemplos.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const SYSTEM = "<|system|>Eres un asistente breve y literal.";
const USER = "<|user|>";
const ASSISTANT = "<|assistant|>\n";
const END = "<|end|>";

function phrases(text: string, domain: string): string[] {
    const values = domain === "codigo"
        ? text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 30 && line.length <= 180)
        : text.split(/(?<=[.!?])\s+/).map((value) => value.trim()).filter((value) => value.length >= 40 && value.length <= 220);
    const result = [];
    for (const value of values) {
        const words = value.split(/\s+/).filter((word) => /^[\p{L}\p{N}]+$/u.test(word));
        for (let length = 1; length <= 5 && length <= words.length; length++) {
            for (let start = 0; start + length <= words.length; start++) {
                result.push(words.slice(start, start + length).join(" "));
                if (result.length >= 500) break;
            }
        }
    }
    return result;
}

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
const tokenizer = new LosslessByteTokenizer(tokens.length);
for (const token of tokens) tokenizer.add(token);

function encode(items: string[]) {
    return items.map((item) => {
        const prompt = `${SYSTEM}${USER}Copia exactamente este fragmento: «${item}»${ASSISTANT}`;
        const promptIds = tokenizer.encode(prompt);
        const answerIds = tokenizer.encode(`${item}${END}`);
        return { input: [...promptIds, ...answerIds], labels: [...new Array(promptIds.length).fill(-100), ...answerIds], answer: item, task: "copia" };
    });
}

const train = [];
const validation = [];
for (const domain of domains) {
    train.push(...phrases(readFileSync(`data/corpora/${domain}-train.txt`, "utf8"), domain));
    validation.push(...phrases(readFileSync(`data/corpora/${domain}-validation.txt`, "utf8"), domain));
}
const uniqueTrain = [...new Set(train)].slice(0, 5000);
const uniqueValidation = [...new Set(validation)].slice(0, 500);
writeFileSync("data/assistant-bpe-copy5k-train.json", `${JSON.stringify({ rows: encode(uniqueTrain) })}\n`, "utf8");
writeFileSync("data/assistant-bpe-copy5k-validation.json", `${JSON.stringify({ rows: encode(uniqueValidation) })}\n`, "utf8");
console.log(`train ${uniqueTrain.length}, validation ${uniqueValidation.length}`);
