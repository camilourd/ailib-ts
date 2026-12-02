// F39: datasets de span para BPE, híbrido y gramática.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const prefixes = ["des", "re", "in", "im", "pre", "sub", "inter", "trans", "anti", "auto", "co", "ex", "extra", "hiper", "micro", "multi", "post", "super", "ultra"];
const endings = [
    "ábamos", "ábais", "abais", "aban", "abas", "aba",
    "íamos", "íais", "ían", "ías", "ía",
    "ieron", "ió", "aste", "aron", "ado", "ido", "ando", "iendo",
    "aremos", "aréis", "arán", "ará", "eremos", "eréis", "erán", "erá",
    "iremos", "iréis", "irán", "irá", "aría", "arías", "arían",
    "amos", "áis", "an", "as", "en", "es", "emos", "éis",
];
const prepositions = ["a", "ante", "bajo", "cabe", "con", "contra", "de", "desde", "durante", "en", "entre", "hacia", "hasta", "mediante", "para", "por", "según", "sin", "so", "sobre", "tras", "versus", "vía"];
const grammar = [
    "me", "te", "se", "lo", "la", "le", "les", "nos", "os",
    "al", "del", "¿", "¡", "«", "»", "…", "—",
    "sin embargo", "por lo tanto", "a pesar de", "ya que", "en cambio",
    "de repente", "sobre todo", "por ejemplo", "es decir", "aunque",
    "ito", "ita", "illos", "illas", "ón", "ona", "azo", "aza",
    "él", "más", "sí", "dé", "sé", "tú", "mí",
];
const variants = {
    "bpe": [] as string[],
    "bpe-hybrid": [...prefixes, ...endings, ...prepositions],
    "bpe-grammar": grammar,
};

function sentences(text: string, domain: string): string[] {
    if (domain === "codigo") {
        return text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 30 && line.length <= 180);
    }
    return text.split(/(?<=[.!?])\s+/).map((value) => value.trim()).filter((value) => value.length >= 40 && value.length <= 220);
}

function find(haystack: number[], needle: number[]): number {
    const starts = Array.from({ length: Math.max(0, haystack.length - needle.length + 1) }, (_, index) => index);
    return starts.find((start) => needle.every((token, offset) => haystack[start + offset] === token)) ?? -1;
}

function build(text: string, domain: string, limit: number, tokenizer: LosslessByteTokenizer) {
    const values = sentences(text, domain);
    const rows = [];
    for (let index = 0; index + 1 < values.length && rows.length < limit; index++) {
        const passage = `${values[index]} ${values[index + 1]}`;
        const words = (values[index] as string).split(/\s+/).filter((word) => /^[\p{L}\p{N}]+$/u.test(word)).slice(0, 5);
        const candidates = Array.from({ length: Math.min(5, words.length) }, (_, offset) => {
            const phrase = words.slice(0, offset + 1).join(" ");
            const question = `Copia exactamente este fragmento: «${phrase}»`;
            const questionIds = tokenizer.encode(`${question}\n`);
            const passageIds = tokenizer.encode(passage);
            const phraseIds = tokenizer.encode(phrase);
            const position = find(passageIds, phraseIds);
            return position < 0
                ? null
                : {
                    input: [...questionIds, ...passageIds],
                    passageStart: questionIds.length,
                    start: questionIds.length + position,
                    end: questionIds.length + position + phraseIds.length,
                    answer: phrase,
                };
        }).filter((row): row is NonNullable<typeof row> => row !== null);
        rows.push(...candidates);
    }
    return rows.slice(0, limit);
}

for (const [name, extras] of Object.entries(variants)) {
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
    const train = [];
    const validation = [];
    for (const domain of domains) {
        train.push(...build(readFileSync(`data/corpora/${domain}-train.txt`, "utf8"), domain, 5000, tokenizer));
        validation.push(...build(readFileSync(`data/corpora/${domain}-validation.txt`, "utf8"), domain, 500, tokenizer));
    }
    writeFileSync(`data/assistant-${name}-span-train.json`, `${JSON.stringify({ rows: train.slice(0, 5000) })}\n`, "utf8");
    writeFileSync(`data/assistant-${name}-span-validation.json`, `${JSON.stringify({ rows: validation.slice(0, 500) })}\n`, "utf8");
    console.log(`${name}: vocab ${tokenizer.vocabularySize}, train ${train.length}, val ${validation.length}`);
}
