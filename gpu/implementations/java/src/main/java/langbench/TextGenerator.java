package langbench;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

/** Continues prompts, always choosing the token with the highest score. */
final class TextGenerator implements Workload {
    private static final int STEPS = 256;
    private static final int MAX_TOKENS = 512;

    private final Generator engine;
    private final List<MemorySegment> prompts;
    private final MemorySegment scores;
    private final int vocabulary;

    TextGenerator(String modelPath, String promptsPath) throws IOException {
        engine = new Generator(modelPath, MAX_TOKENS);
        vocabulary = engine.vocabulary();
        scores = Arena.global().allocate(ValueLayout.JAVA_FLOAT, vocabulary);
        prompts = Files.readAllLines(Path.of(promptsPath)).stream().map(TextGenerator::parse).toList();
    }

    /** Generates 256 tokens for one prompt and times each token. The first includes reading the prompt. */
    @Override
    public Round runRound(int round) {
        Round result = new Round(STEPS);
        int token = 0;
        for (int step = 0; step < STEPS; step++) {
            long start = System.nanoTime();
            result.engineNs()[step] = step == 0 ? engine.prompt(prompts.get(round), scores) : engine.next(token, scores);
            token = highest();
            result.itemNs()[step] = System.nanoTime() - start;
            result.output()[step] = token;
        }
        return result;
    }

    private int highest() {
        int best = 0;
        float bestScore = scores.getAtIndex(ValueLayout.JAVA_FLOAT, 0);
        for (int i = 1; i < vocabulary; i++) {
            float score = scores.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            if (score > bestScore) {
                best = i;
                bestScore = score;
            }
        }
        return best;
    }

    private static MemorySegment parse(String line) {
        int[] tokens = Arrays.stream(line.split(" ")).mapToInt(Integer::parseInt).toArray();
        return Arena.global().allocateFrom(ValueLayout.JAVA_INT, tokens);
    }
}
