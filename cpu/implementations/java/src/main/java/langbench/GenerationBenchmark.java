package langbench;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

/** Single shot mode makes each JMH iteration exactly one generation. */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.SingleShotTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Fork(1)
@Warmup(iterations = 10)
@Measurement(iterations = 10)
public class GenerationBenchmark {
    private static final int STEPS = 256;

    private final List<Generation> generations = new ArrayList<>();
    private Model model;

    @Setup(Level.Trial)
    public void load() throws IOException {
        model = Model.load(Path.of(requiredEnv("LANG_BENCH_MODEL")), Kernel.parse(requiredEnv("LANG_BENCH_KERNEL")));
    }

    @Benchmark
    public Generation generation() {
        Generation generation = model.generate(STEPS);
        generations.add(generation);
        return generation;
    }

    @TearDown(Level.Trial)
    public void writeTrace() throws IOException {
        long peakKb = peakMemoryKb();
        String tokenNs = generations.stream().map(g -> Arrays.toString(g.tokenNs())).collect(Collectors.joining(","));
        String trace = "{\"peak_memory_kb\":%d,\"tokens\":%s,\"token_ns\":[%s]}"
                .formatted(peakKb, Arrays.toString(generations.getLast().tokens()), tokenNs);
        Files.writeString(Path.of(requiredEnv("LANG_BENCH_TRACE")), trace);
    }

    private static String requiredEnv(String name) {
        String value = System.getenv(name);
        if (value == null) throw new IllegalStateException("missing " + name);
        return value;
    }

    private static long peakMemoryKb() throws IOException {
        try (var lines = Files.lines(Path.of("/proc/self/status"))) {
            String line = lines.filter(l -> l.startsWith("VmHWM:")).findFirst().orElseThrow();
            return Long.parseLong(line.replaceAll("\\D", ""));
        }
    }
}
