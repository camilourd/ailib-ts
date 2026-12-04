// F73: 10 combinaciones de tokenizer para screening.
import { readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const prefixes = ["des", "re", "in", "im", "pre", "sub", "inter", "trans", "anti", "auto", "co", "ex", "extra", "hiper", "micro", "multi", "post", "super", "ultra"];
const suffixes = ["ábamos", "ábais", "abais", "aban", "abas", "aba", "íamos", "íais", "ían", "ías", "ía", "ieron", "ió", "aste", "aron", "ado", "ido", "ando", "iendo", "aremos", "aréis", "arán", "ará", "eremos", "eréis", "erán", "erá", "iremos", "iréis", "irán", "irá", "aría", "arías", "arían", "amos", "áis", "an", "as", "en", "es", "emos", "éis"];
const prepositions = ["a", "ante", "bajo", "cabe", "con", "contra", "de", "desde", "durante", "en", "entre", "hacia", "hasta", "mediante", "para", "por", "según", "sin", "so", "sobre", "tras", "versus", "vía"];
const symbols = ["```", "## ", "**", "- ", "> ", "[]", "()", "{}", "=>", "->", "!=", "==", "===", "//", "/*", "*/", "&&", "||", ";", "    ", "\n\n", "def ", "return ", "const ", "let ", "function ", "class ", "import "];
const grammar = ["me", "te", "se", "lo", "la", "le", "les", "nos", "os", "al", "del", "¿", "¡", "«", "»", "…", "—", "sin embargo", "por lo tanto", "a pesar de", "ya que", "en cambio", "de repente", "sobre todo", "por ejemplo", "es decir", "aunque", "ito", "ita", "illos", "illas", "ón", "ona", "azo", "aza", "él", "más", "sí", "dé", "sé", "tú", "mí"];

const combos: Record<string, string[]> = {
    "sweep-00-base": [],
    "sweep-01-prefix": prefixes,
    "sweep-02-suffix": suffixes,
    "sweep-03-prefix-suffix": [...prefixes, ...suffixes],
    "sweep-04-prepositions": prepositions,
    "sweep-05-prefix-suffix-preps": [...prefixes, ...suffixes, ...prepositions],
    "sweep-06-symbols": symbols,
    "sweep-07-grammar": grammar,
    "sweep-08-prefix-suffix-symbols": [...prefixes, ...suffixes, ...symbols],
    "sweep-09-all": [...prefixes, ...suffixes, ...prepositions, ...symbols, ...grammar],
};

const mixture = ["narrativo", "tecnico", "codigo"]
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const raw = new BPETokenizer();
raw.train(mixture, { vocabularySize: 2048 });

const baseTokens: Uint8Array[] = [];
const seenBase = new Set<string>();
for (let byte = 0; byte < 256; byte++) {
    baseTokens.push(Uint8Array.from([byte]));
    seenBase.add(String.fromCharCode(byte));
}
for (let id = 0; id < raw.vocabularySize; id++) {
    const text = raw.decode([id]);
    if (!text.includes("\uFFFD")) {
        const bytes = new TextEncoder().encode(text);
        const key = String.fromCharCode(...bytes);
        if (!seenBase.has(key)) {
            seenBase.add(key);
            baseTokens.push(bytes);
        }
    }
}

function tokenizerFor(extras: string[]): LosslessByteTokenizer {
    const tokens = [...baseTokens];
    const seen = new Set(seenBase);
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

const append = (target: number[], values: number[]) => {
    for (const value of values) target.push(value);
};

const sources = [
    ["data/quijote-full.txt", "latin1"],
    ["data/lazarillo-full.txt", "utf8"],
    ["data/corpora/narrativo-train.txt", "utf8"],
] as const;
const technical = readFileSync("data/corpora/tecnico-train.txt", "utf8");
const code = readFileSync("data/corpora/codigo-train.txt", "utf8");

const manifest: Record<string, { extras: number; vocabulary: number }> = {};
for (const [name, extras] of Object.entries(combos)) {
    const tokenizer = tokenizerFor(extras);
    const train: number[] = [];
    for (const [path, encoding] of sources) append(train, tokenizer.encode(readFileSync(path, encoding)));
    for (let repeat = 0; repeat < 4; repeat++) {
        append(train, tokenizer.encode(technical));
        append(train, tokenizer.encode(code));
    }
    const testSets: Record<string, number[]> = {};
    const validationSets: Record<string, number[]> = {};
    const bytes: Record<string, number> = {};
    for (const domain of ["narrativo", "tecnico", "codigo"]) {
        const validation = readFileSync(`data/corpora/${domain}-validation.txt`, "utf8");
        const test = readFileSync(`data/corpora/${domain}-test.txt`, "utf8");
        validationSets[domain] = tokenizer.encode(validation);
        testSets[domain] = tokenizer.encode(test);
        bytes[domain] = Buffer.byteLength(test);
    }
    bytes.test = bytes.narrativo as number;
    writeFileSync(
        `data/gpu/${name}.json`,
        `${JSON.stringify({
            name, vocabulary: tokenizer.vocabularySize, exact: true,
            trainTokens: train, testTokens: testSets.narrativo, externalTokens: validationSets.narrativo,
            testSets, validationSets, bytes,
        })}\n`,
        "utf8",
    );
    manifest[name] = { extras: extras.length, vocabulary: tokenizer.vocabularySize };
    console.log(name, train.length, tokenizer.vocabularySize);
}
writeFileSync("data/gpu/tokenizer-sweep.json", `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
