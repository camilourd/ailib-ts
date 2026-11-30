// F18: tokenizers únicos sobre mezcla balanceada para SFT comparable.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";

import { BPETokenizer } from "../../src/data/bpe.ts";
import { LosslessByteTokenizer } from "../../src/data/lossless.ts";
import { UnigramTokenizer } from "../../src/data/unigram.ts";

const domains = ["narrativo", "tecnico", "codigo"] as const;
const mixture = domains
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");

function wrapBPE(vocabularySize: number): { tokenizer: LosslessByteTokenizer; vocab: number } {
    const raw = new BPETokenizer();
    raw.train(mixture, { vocabularySize });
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
    return { tokenizer, vocab: raw.vocabularySize };
}

function encodeAll(tokenizer: { encode(text: string): number[]; decode(tokens: readonly number[]): string }, name: string, vocabulary: number): void {
    const trainTokens: number[] = [];
    const testSets: Record<string, number[]> = {};
    const validationSets: Record<string, number[]> = {};
    const bytes: Record<string, number> = {};
    for (const domain of domains) {
        const train = readFileSync(`data/corpora/${domain}-train.txt`, "utf8");
        const validation = readFileSync(`data/corpora/${domain}-validation.txt`, "utf8");
        const test = readFileSync(`data/corpora/${domain}-test.txt`, "utf8");
        const trainIds = tokenizer.encode(train);
        const validationIds = tokenizer.encode(validation);
        const testIds = tokenizer.encode(test);
        if (
            tokenizer.decode(trainIds) !== train ||
            tokenizer.decode(validationIds) !== validation ||
            tokenizer.decode(testIds) !== test
        ) {
            throw new Error(`${name}/${domain} no es lossless`);
        }
        trainTokens.push(...trainIds);
        validationSets[domain] = validationIds;
        testSets[domain] = testIds;
        bytes[domain] = Buffer.byteLength(test);
    }
    bytes.test = bytes.narrativo as number;
    bytes.external = bytes.narrativo as number;
    writeFileSync(
        `data/gpu/${name}.json`,
        `${JSON.stringify({
            name,
            vocabulary,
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
    console.log(`${name}: vocab ${vocabulary}, train ${trainTokens.length}`);
}

mkdirSync("data/gpu", { recursive: true });
const bpe = wrapBPE(2048);
encodeAll(bpe.tokenizer, "f18-mixture-bpe-2k", bpe.vocab);

const unigram = new UnigramTokenizer();
unigram.train(mixture, { vocabularySize: 2048, iterations: 2, minFrequency: 2 });
encodeAll(unigram, "f18-mixture-unigram-2k", unigram.vocabularySize);
