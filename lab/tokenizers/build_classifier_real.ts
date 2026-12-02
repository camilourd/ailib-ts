// F46: clasificador con docs/código reales y variantes de tokenizer.
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const prefixes = ["des", "re", "in", "im", "pre", "sub", "inter", "trans", "anti", "auto", "co", "ex", "extra", "hiper", "micro", "multi", "post", "super", "ultra"];
const endings = ["ábamos", "ábais", "abais", "aban", "abas", "aba", "íamos", "íais", "ían", "ías", "ía", "ieron", "ió", "aste", "aron", "ado", "ido", "ando", "iendo", "aremos", "aréis", "arán", "ará", "eremos", "eréis", "erán", "erá", "iremos", "iréis", "irán", "irá", "aría", "arías", "arían", "amos", "áis", "an", "as", "en", "es", "emos", "éis"];
const prepositions = ["a", "ante", "bajo", "cabe", "con", "contra", "de", "desde", "durante", "en", "entre", "hacia", "hasta", "mediante", "para", "por", "según", "sin", "so", "sobre", "tras", "versus", "vía"];
const grammar = ["me", "te", "se", "lo", "la", "le", "les", "nos", "os", "al", "del", "¿", "¡", "«", "»", "…", "—", "sin embargo", "por lo tanto", "a pesar de", "ya que", "en cambio", "de repente", "sobre todo", "por ejemplo", "es decir", "aunque", "ito", "ita", "illos", "illas", "ón", "ona", "azo", "aza", "él", "más", "sí", "dé", "sé", "tú", "mí"];
const variants = { bpe: [] as string[], "bpe-hybrid": [...prefixes, ...endings, ...prepositions], "bpe-grammar": grammar };

function files(directory: string, extension: string): string[] {
    const result: string[] = [];
    for (const entry of readdirSync(directory, { withFileTypes: true })) {
        const path = join(directory, entry.name);
        if (entry.isDirectory()) result.push(...files(path, extension));
        else if (entry.name.endsWith(extension)) result.push(path);
    }
    return result;
}

function chunks(text: string, size: number): string[] {
    const lines = text.split("\n").map((line) => line.trim()).filter(Boolean);
    const result = [];
    for (let index = 0; index + size <= lines.length; index += size) {
        result.push(lines.slice(index, index + size).join("\n"));
    }
    return result;
}

function narrative(text: string): string[] {
    const sentences = text.split(/(?<=[.!?])\s+/).map((value) => value.trim()).filter((value) => value.length >= 30);
    const result = [];
    for (let index = 0; index + 2 < sentences.length; index += 2) result.push(sentences.slice(index, index + 3).join(" "));
    return result;
}

function tokenizerFor(name: string, extras: string[]): LosslessByteTokenizer {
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

const docs = files("docs", ".md");
const code = [...files("src", ".ts"), ...files("lab", ".ts")];
const docChunks = [
    ...docs.flatMap((path) => chunks(readFileSync(path, "utf8"), 8)),
    ...chunks(readFileSync("data/corpora/tecnico-train.txt", "utf8"), 8),
].filter((value) => value.length >= 200);
const codeChunks = [
    ...code.flatMap((path) => chunks(readFileSync(path, "utf8"), 10)),
    ...chunks(readFileSync("data/corpora/codigo-train.txt", "utf8"), 10),
].filter((value) => value.length >= 200);
const technicalValidation = chunks(readFileSync("data/corpora/tecnico-validation.txt", "utf8"), 8).filter((value) => value.length >= 200);
const codeValidation = chunks(readFileSync("data/corpora/codigo-validation.txt", "utf8"), 10).filter((value) => value.length >= 200);
const narrativeChunks = ["narrativo"].flatMap((domain) => narrative(readFileSync(`data/corpora/${domain}-train.txt`, "utf8")));
const narrativeValidation = narrative(readFileSync("data/corpora/narrativo-validation.txt", "utf8"));

for (const [name, extras] of Object.entries(variants)) {
    const tokenizer = tokenizerFor(name, extras);
    const buildRows = (items: string[], label: number) => items.map((text) => ({
        input: tokenizer.encode(
            `<|system|>Eres un asistente breve y literal.<|user|>Clasifica el dominio: narrativo, técnico o código.\n${text}<|assistant|>`
        ),
        label,
    }));
    const train = [
        ...buildRows(narrativeChunks.slice(0, 1000), 0),
        ...buildRows(docChunks.slice(0, 1000), 1),
        ...buildRows(codeChunks.slice(0, 1000), 2),
    ];
    const validation = [
        ...buildRows(narrativeValidation.slice(0, 100), 0),
        ...buildRows(technicalValidation.slice(0, 100), 1),
        ...buildRows(codeValidation.slice(0, 100), 2),
    ];
    writeFileSync(`data/classifier-real-${name}-train.json`, `${JSON.stringify({ rows: train })}\n`, "utf8");
    writeFileSync(`data/classifier-real-${name}-validation.json`, `${JSON.stringify({ rows: validation })}\n`, "utf8");
    console.log(`${name}: train ${train.length}, val ${validation.length}`);
}
