// F78: datos expandidos para WordPiece y Unigram.
import { readFileSync, writeFileSync } from "node:fs";

import { UnigramTokenizer } from "../../src/data/unigram.ts";
import { WordPieceTokenizer } from "../../src/data/wordpiece.ts";

const mixture = ["narrativo", "tecnico", "codigo"]
    .map((domain) => readFileSync(`data/corpora/${domain}-train.txt`, "utf8").slice(0, 50000))
    .join("\n");
const wordpiece = new WordPieceTokenizer();
wordpiece.train(mixture, { vocabularySize: 2048, minFrequency: 5 });
const unigram = new UnigramTokenizer();
unigram.train(mixture, { vocabularySize: 2048, iterations: 2, minFrequency: 2 });

const technical = readFileSync("data/corpora/tecnico-train.txt", "utf8");
const code = readFileSync("data/corpora/codigo-train.txt", "utf8");

function build(name: string, tokenizer: WordPieceTokenizer | UnigramTokenizer, vocabulary: number) {
    const train: number[] = [];
    const append = (values: number[]) => {
        for (const value of values) train.push(value);
    };
    for (const [path, encoding] of [["data/quijote-full.txt", "latin1"], ["data/lazarillo-full.txt", "utf8"], ["data/corpora/narrativo-train.txt", "utf8"]] as const) {
        append(tokenizer.encode(readFileSync(path, encoding)));
    }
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
    bytes.test = bytes.narrativo as number;
    bytes.external = bytes.narrativo as number;
    writeFileSync(`data/gpu/${name}.json`, `${JSON.stringify({
        name, vocabulary, exact: true, trainTokens: train,
        testTokens: testSets.narrativo, externalTokens: validationSets.narrativo,
        testSets, validationSets, bytes,
    })}\n`, "utf8");
    console.log(name, train.length, vocabulary);
}

build("f18-expanded-wordpiece", wordpiece, (wordpiece as unknown as { vocabularySize: number }).vocabularySize);
build("f18-expanded-unigram", unigram, (unigram as unknown as { vocabularySize: number }).vocabularySize);
