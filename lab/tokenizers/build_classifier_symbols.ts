// F80: dataset de clasificación tokenizado con símbolos.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const symbols = ["```", "## ", "**", "- ", "> ", "[]", "()", "{}", "=>", "->", "!=", "==", "===", "//", "/*", "*/", "&&", "||", ";", "    ", "\n\n", "def ", "return ", "const ", "let ", "function ", "class ", "import "];
const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains.map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000)).join("\n");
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

function passages(text: string, domain: string, limit: number) {
    if (domain === "codigo") {
        const lines = text.split("\n").map((line) => line.trim()).filter((line) => line.length >= 20 && line.length <= 300);
        return Array.from({ length: Math.max(0, lines.length - 2) }, (_, index) => lines.slice(index, index + 3).join("\n")).slice(0, limit);
    }
    const sentences = text.split(/(?<=[.!?])\s+/).map((value) => value.trim()).filter((value) => value.length >= 30);
    return Array.from({ length: Math.max(0, sentences.length - 2) }, (_, index) => sentences.slice(index, index + 3).join(" ")).slice(0, limit);
}

const labels = { narrativo: 0, tecnico: 1, codigo: 2 } as const;
const train = [];
const validation = [];
for (const domain of domains) {
    for (const passage of passages(readFileSync(`data/corpora/${domain}-train.txt`, "utf8"), domain, 1000)) {
        train.push({
            input: tokenizer.encode(`<|system|>Eres un asistente breve y literal.<|user|>Clasifica el dominio: narrativo, técnico o código.\n${passage}<|assistant|>`),
            label: labels[domain],
        });
    }
    for (const passage of passages(readFileSync(`data/corpora/${domain}-validation.txt`, "utf8"), domain, 100)) {
        validation.push({
            input: tokenizer.encode(`<|system|>Eres un asistente breve y literal.<|user|>Clasifica el dominio: narrativo, técnico o código.\n${passage}<|assistant|>`),
            label: labels[domain],
        });
    }
}
writeFileSync("data/classifier-symbols-train.json", `${JSON.stringify({ rows: train })}\n`, "utf8");
writeFileSync("data/classifier-symbols-validation.json", `${JSON.stringify({ rows: validation })}\n`, "utf8");
console.log(`train ${train.length}, validation ${validation.length}`);
