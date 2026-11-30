// F26: currículum de copia corta + clasificación + primera oración.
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

function units(text: string, domain: string): string[] {
    if (domain === "codigo") {
        return text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 30 && line.length <= 180);
    }
    return text
        .split(/(?<=[.!?])\s+/)
        .map((value) => value.trim())
        .filter((value) => value.length >= 40 && value.length <= 220);
}

function rows(text: string, domain: string): Array<{ instruction: string; passage: string; answer: string; task: string }> {
    const values = units(text, domain);
    const result = [];
    for (let index = 0; index + 1 < values.length && result.length < 300; index++) {
        const first = (values[index] as string).slice(0, 50);
        const second = (values[index + 1] as string).slice(0, 30);
        const passage = `${first} ${second}`;
        const words = first.split(/\s+/).slice(0, 4).join(" ");
        result.push({ instruction: "Clasifica el dominio: narrativo, técnico o código.", passage, answer: domain, task: "clasificacion" });
        result.push({ instruction: `Copia exactamente este fragmento: «${words}»`, passage, answer: words, task: "copia_corta" });
        result.push({ instruction: "¿Cuál es la primera oración del pasaje?", passage, answer: first, task: "primera_oracion" });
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

function encode(items: Array<{ instruction: string; passage: string; answer: string; task: string }>) {
    return items.map((item) => {
        const prompt = `${SYSTEM}${USER}${item.instruction}\n${item.passage}${ASSISTANT}`;
        const promptIds = tokenizer.encode(prompt);
        const answerIds = tokenizer.encode(`${item.answer}${END}`);
        return { input: [...promptIds, ...answerIds], labels: [...new Array(promptIds.length).fill(-100), ...answerIds], answer: item.answer, task: item.task };
    });
}

const train = [];
const validation = [];
for (const domain of domains) {
    train.push(...rows(readFileSync(`data/corpora/${domain}-train.txt`, "utf8"), domain));
    validation.push(...rows(readFileSync(`data/corpora/${domain}-validation.txt`, "utf8"), domain));
}
writeFileSync("data/assistant-bpe-curriculum-train.json", `${JSON.stringify({ rows: encode(train.slice(0, 900)) })}\n`, "utf8");
writeFileSync("data/assistant-bpe-curriculum-validation.json", `${JSON.stringify({ rows: encode(validation.slice(0, 180)) })}\n`, "utf8");
console.log(`train ${train.length}, validation ${validation.length}`);
