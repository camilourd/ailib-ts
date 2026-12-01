// F37: dataset de extracción de spans para copia.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");

function sentences(text: string, domain: string): string[] {
    if (domain === "codigo") {
        return text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 30 && line.length <= 180);
    }
    return text.split(/(?<=[.!?])\s+/).map((value) => value.trim()).filter((value) => value.length >= 40 && value.length <= 220);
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

function find(haystack: number[], needle: number[]): number {
    for (let start = 0; start + needle.length <= haystack.length; start++) {
        let match = true;
        for (let offset = 0; offset < needle.length; offset++) {
            if (haystack[start + offset] !== needle[offset]) {
                match = false;
                break;
            }
        }
        if (match) return start;
    }
    return -1;
}

function build(text: string, domain: string, limit: number) {
    const values = sentences(text, domain);
    const rows = [];
    for (let index = 0; index + 1 < values.length && rows.length < limit; index++) {
        const passage = `${values[index]} ${values[index + 1]}`;
        const words = (values[index] as string).split(/\s+/).filter((word) => /^[\p{L}\p{N}]+$/u.test(word)).slice(0, 5);
        for (let length = 1; length <= Math.min(5, words.length); length++) {
            const phrase = words.slice(0, length).join(" ");
            const question = `Copia exactamente este fragmento: «${phrase}»`;
            const questionIds = tokenizer.encode(`${question}\n`);
            const passageIds = tokenizer.encode(passage);
            const phraseIds = tokenizer.encode(phrase);
            const offset = find(passageIds, phraseIds);
            if (offset < 0) continue;
            rows.push({
                input: [...questionIds, ...passageIds],
                passageStart: questionIds.length,
                start: questionIds.length + offset,
                end: questionIds.length + offset + phraseIds.length,
                answer: phrase,
            });
            if (rows.length >= limit) break;
        }
    }
    return rows;
}

const train = [];
const validation = [];
for (const domain of domains) {
    train.push(...build(readFileSync(`data/corpora/${domain}-train.txt`, "utf8"), domain, 5000));
    validation.push(...build(readFileSync(`data/corpora/${domain}-validation.txt`, "utf8"), domain, 500));
}
writeFileSync("data/assistant-bpe-span-train.json", `${JSON.stringify({ rows: train.slice(0, 5000) })}\n`, "utf8");
writeFileSync("data/assistant-bpe-span-validation.json", `${JSON.stringify({ rows: validation.slice(0, 500) })}\n`, "utf8");
console.log(`span train ${train.length}, validation ${validation.length}`);
