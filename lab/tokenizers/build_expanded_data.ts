// F56: corpus ampliado para 30M, reutilizando el tokenizer BPE F18.
import { readFileSync, writeFileSync } from "node:fs";

import { LosslessByteTokenizer } from "../../src/data/lossless.ts";

const vocab = JSON.parse(readFileSync("data/tokenizer-f18-bpe-vocab.json", "utf8")) as string[];
const tokenizer = new LosslessByteTokenizer(vocab.length);
for (const value of vocab) tokenizer.add(Buffer.from(value, "base64"));

const trainTokens: number[] = [];
const append = (tokens: number[]) => {
    for (const token of tokens) trainTokens.push(token);
};
for (const path of ["data/quijote-full.txt", "data/lazarillo-full.txt", "data/corpora/narrativo-train.txt"]) {
    append(tokenizer.encode(readFileSync(path, "utf8")));
}
const technical = readFileSync("data/corpora/tecnico-train.txt", "utf8");
const code = readFileSync("data/corpora/codigo-train.txt", "utf8");
for (let repeat = 0; repeat < 4; repeat++) {
    append(tokenizer.encode(technical));
    append(tokenizer.encode(code));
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
writeFileSync(
    "data/gpu/f18-expanded-bpe.json",
    `${JSON.stringify({
        name: "f18-expanded-bpe",
        vocabulary: vocab.length,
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
console.log(`train ${trainTokens.length} tokens, vocab ${vocab.length}`);
