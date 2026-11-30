// F18.6: tokenizer híbrido morfológico + preposiciones y datos del asistente.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const endings = [
    "ábamos", "ábais", "abais", "aban", "abas", "aba",
    "íamos", "íais", "ían", "ías", "ía",
    "ieron", "ió", "aste", "aron", "ado", "ido", "ando", "iendo",
    "aremos", "aréis", "arán", "ará", "eremos", "eréis", "erán", "erá",
    "iremos", "iréis", "irán", "irá", "aría", "arías", "arían",
    "amos", "áis", "an", "as", "en", "es", "emos", "éis",
];
const prefixes = [
    "des", "re", "in", "im", "pre", "sub", "inter", "trans", "anti",
    "auto", "co", "ex", "extra", "hiper", "micro", "multi", "post",
    "super", "ultra",
];
const prepositions = [
    "a", "ante", "bajo", "cabe", "con", "contra", "de", "desde", "durante",
    "en", "entre", "hacia", "hasta", "mediante", "para", "por", "según",
    "sin", "so", "sobre", "tras", "versus", "vía",
];
const extras = [...prefixes, ...endings, ...prepositions].map((text) => new TextEncoder().encode(text));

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

const trainTokens: number[] = [];
const testSets: Record<string, number[]> = {};
const validationSets: Record<string, number[]> = {};
const bytes: Record<string, number> = {};
for (const domain of domains) {
    const train = readFileSync(`data/corpora/${domain}-train.txt`, "utf8");
    const validation = readFileSync(`data/corpora/${domain}-validation.txt`, "utf8");
    const test = readFileSync(`data/corpora/${domain}-test.txt`, "utf8");
    trainTokens.push(...tokenizer.encode(train));
    validationSets[domain] = tokenizer.encode(validation);
    testSets[domain] = tokenizer.encode(test);
    bytes[domain] = Buffer.byteLength(test);
}
bytes.test = bytes.narrativo as number;
bytes.external = bytes.narrativo as number;
writeFileSync(
    "data/gpu/f18-mixture-bpe-hybrid.json",
    `${JSON.stringify({
        name: "f18-mixture-bpe-hybrid",
        vocabulary: tokenizer.vocabularySize,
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

const SYSTEM = "<|system|>Eres un asistente breve y literal.";
const USER = "<|user|>";
const ASSISTANT = "<|assistant|>";
const END = "<|end|>";
function encodeItems(items: Array<{ instruction: string; passage: string; answer: string }>) {
    return items.map((item) => {
        const prompt = `${SYSTEM}${USER}${item.instruction}\n${item.passage}${ASSISTANT}`;
        const promptIds = tokenizer.encode(prompt);
        const answerIds = tokenizer.encode(`${item.answer}${END}`);
        return { input: [...promptIds, ...answerIds], labels: [...new Array(promptIds.length).fill(-100), ...answerIds], answer: item.answer };
    });
}
function units(text: string, domain: string): string[] {
    if (domain === "codigo") {
        return text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 30 && line.length <= 180);
    }
    return text.split(/(?<=[.!?])\s+/).map((value) => value.trim()).filter((value) => value.length >= 40 && value.length <= 220);
}
function examples(text: string, domain: string): Array<{ instruction: string; passage: string; answer: string }> {
    const values = units(text, domain);
    const result = [];
    for (let index = 0; index + 1 < values.length && result.length < 120; index++) {
        const first = (values[index] as string).slice(0, 50);
        const second = (values[index + 1] as string).slice(0, 30);
        const passage = `${first} ${second}`;
        result.push({ instruction: "Resume el pasaje en una sola oración.", passage, answer: first });
        result.push({ instruction: "¿Cuál es la primera oración del pasaje?", passage, answer: first });
        result.push({ instruction: "Clasifica el dominio: narrativo, técnico o código.", passage, answer: domain });
    }
    return result;
}

const train = [];
const validation = [];
for (const domain of domains) {
    train.push(...examples(readFileSync(`data/corpora/${domain}-train.txt`, "utf8"), domain));
    validation.push(...examples(readFileSync(`data/corpora/${domain}-validation.txt`, "utf8"), domain));
}
writeFileSync("data/assistant-bpe-hybrid-train.json", `${JSON.stringify({ rows: encodeItems(train.slice(0, 360)) })}\n`, "utf8");
writeFileSync("data/assistant-bpe-hybrid-validation.json", `${JSON.stringify({ rows: encodeItems(validation.slice(0, 81)) })}\n`, "utf8");

const oodUnits = units(readFileSync("data/lazarillo.txt", "utf8"), "narrativo");
const ood = [];
for (let index = 0; index + 1 < oodUnits.length && ood.length < 150; index++) {
    const first = (oodUnits[index] as string).slice(0, 50);
    const second = (oodUnits[index + 1] as string).slice(0, 30);
    const passage = `${first} ${second}`;
    ood.push({ instruction: "Resume el pasaje en una sola oración.", passage, answer: first });
    ood.push({ instruction: "¿Cuál es la primera oración del pasaje?", passage, answer: first });
    ood.push({ instruction: "Clasifica el dominio: narrativo, técnico o código.", passage, answer: "narrativo" });
}
writeFileSync("data/assistant-bpe-hybrid-ood.json", `${JSON.stringify({ rows: encodeItems(ood) })}\n`, "utf8");
console.log(`hybrid vocab ${tokenizer.vocabularySize}; train ${train.length}; ood ${ood.length}`);
