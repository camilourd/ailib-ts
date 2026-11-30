// F18.1: dataset de instrucciones para el asistente extractivo.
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

function sentences(text: string, domain: string): string[] {
    if (domain === "codigo") {
        return text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 30 && line.length <= 180);
    }
    return text
        .split(/(?<=[.!?])\s+/)
        .map((value) => value.trim())
        .filter((value) => value.length >= 40 && value.length <= 220);
}

function examples(text: string, domain: string, limit: number): Array<{ instruction: string; passage: string; answer: string }> {
    const units = sentences(text, domain);
    const result: Array<{ instruction: string; passage: string; answer: string }> = [];
    for (let index = 0; index + 1 < units.length && result.length < limit; index++) {
        const first = (units[index] as string).slice(0, 50);
        const second = (units[index + 1] as string).slice(0, 30);
        const passage = `${first} ${second}`;
        result.push({ instruction: "Resume el pasaje en una sola oraciÃ³n.", passage, answer: first });
        result.push({ instruction: "Â¿CuÃ¡l es la primera oraciÃ³n del pasaje?", passage, answer: first });
        result.push({ instruction: "Clasifica el dominio: narrativo, tÃ©cnico o cÃ³digo.", passage, answer: domain });
    }
    return result;
}

function encode(tokenizer: { encode(text: string): number[]; decode(tokens: readonly number[]): string }, items: Array<{ instruction: string; passage: string; answer: string }>, maxLength = 192) {
    const rows = [];
    for (const item of items) {
        const prompt = `${SYSTEM}${USER}${item.instruction}\n${item.passage}${ASSISTANT}`;
        const promptIds = tokenizer.encode(prompt);
        const answerIds = tokenizer.encode(`${item.answer}${END}`);
        const ids = [...promptIds, ...answerIds].slice(0, maxLength);
        const labels = [
            ...new Array(Math.min(promptIds.length, maxLength)).fill(-100),
            ...answerIds,
        ].slice(0, maxLength);
        if (ids.length > promptIds.length + 1) {
            rows.push({ input: ids, labels, task: item.instruction, answer: item.answer, domain: item.answer });
        }
    }
    return rows;
}

function build(name: string, tokenizer: { encode(text: string): number[]; decode(tokens: readonly number[]): string }) {
    const trainItems = [];
    const validationItems = [];
    for (const domain of domains) {
        const train = readFileSync(`data/corpora/${domain}-train.txt`, "utf8");
        const validation = readFileSync(`data/corpora/${domain}-validation.txt`, "utf8");
        trainItems.push(...examples(train, domain, 120));
        validationItems.push(...examples(validation, domain, 25));
    }
    const train = encode(tokenizer, trainItems.slice(0, 1000));
    const validation = encode(tokenizer, validationItems.slice(0, 200));
    writeFileSync(`data/${name}-train.json`, `${JSON.stringify({ rows: train })}\n`, "utf8");
    writeFileSync(`data/${name}-validation.json`, `${JSON.stringify({ rows: validation })}\n`, "utf8");
    console.log(`${name}: train ${train.length}, validation ${validation.length}`);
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
    const text = rawBpe.decode([id]);
    if (!text.includes("\uFFFD")) {
        const bytes = new TextEncoder().encode(text);
        const key = String.fromCharCode(...bytes);
        if (!seen.has(key)) {
            seen.add(key);
            bpeTokens.push(bytes);
        }
    }
}
const bpe = new LosslessByteTokenizer(bpeTokens.length);
for (const token of bpeTokens) bpe.add(token);
build("assistant-bpe-v2", bpe);

const unigram = new UnigramTokenizer();
unigram.train(mixture, { vocabularySize: 2048, iterations: 2, minFrequency: 2 });
build("assistant-unigram-v2", unigram);

