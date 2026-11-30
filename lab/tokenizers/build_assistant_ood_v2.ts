// F18.3: set fuera de dominio (Lazarillo) para el asistente.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";
import { UnigramTokenizer } from "../../src/data/unigram.ts";

const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const SYSTEM = "<|system|>Eres un asistente breve y literal.";
const USER = "<|user|>";
const ASSISTANT = "<|assistant|>\n";
const END = "<|end|>";

function encode(tokenizer: { encode(text: string): number[] }, items: Array<{ instruction: string; passage: string; answer: string }>) {
    return items.map((item) => {
        const prompt = `${SYSTEM}${USER}${item.instruction}\n${item.passage}${ASSISTANT}`;
        const promptIds = tokenizer.encode(prompt);
        const answerIds = tokenizer.encode(`${item.answer}${END}`);
        return {
            input: [...promptIds, ...answerIds],
            labels: [...new Array(promptIds.length).fill(-100), ...answerIds],
            answer: item.answer,
            promptLength: promptIds.length,
        };
    });
}

const text = readFileSync("data/lazarillo.txt", "utf8");
const units = text
    .split(/(?<=[.!?])\s+/)
    .map((value) => value.trim())
    .filter((value) => value.length >= 40 && value.length <= 220);
const items = [];
for (let index = 0; index + 1 < units.length && items.length < 150; index++) {
    const first = (units[index] as string).slice(0, 50);
    const second = (units[index + 1] as string).slice(0, 30);
    const passage = `${first} ${second}`;
    items.push({ instruction: "Resume el pasaje en una sola oraciÃ³n.", passage, answer: first });
    items.push({ instruction: "Â¿CuÃ¡l es la primera oraciÃ³n del pasaje?", passage, answer: first });
    items.push({ instruction: "Clasifica el dominio: narrativo, tÃ©cnico o cÃ³digo.", passage, answer: "narrativo" });
}

const rawBpe = new BPETokenizer();
rawBpe.train(mixture, { vocabularySize: 2048 });
const bpeTokens: Uint8Array[] = [];
const seen = new Set<string>();
for (let byte = 0; byte < 256; byte++) {
    bpeTokens.push(Uint8Array.from([byte]));
    seen.add(String.fromCharCode(byte));
}
for (let id = 0; id < rawBpe.vocabularySize; id++) {
    const value = rawBpe.decode([id]);
    if (!value.includes("\uFFFD")) {
        const bytes = new TextEncoder().encode(value);
        const key = String.fromCharCode(...bytes);
        if (!seen.has(key)) {
            seen.add(key);
            bpeTokens.push(bytes);
        }
    }
}
const bpe = new LosslessByteTokenizer(bpeTokens.length);
for (const token of bpeTokens) bpe.add(token);
writeFileSync("data/assistant-bpe-v2-ood.json", `${JSON.stringify({ rows: encode(bpe, items) })}\n`, "utf8");

const unigram = new UnigramTokenizer();
unigram.train(mixture, { vocabularySize: 2048, iterations: 2, minFrequency: 2 });
writeFileSync("data/assistant-unigram-v2-ood.json", `${JSON.stringify({ rows: encode(unigram, items) })}\n`, "utf8");
console.log(`ood: ${items.length} examples`);

