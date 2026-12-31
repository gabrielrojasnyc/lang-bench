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

/** Single shot mode makes each JMH iteration exactly one round. The harness sets the warmup count. */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.SingleShotTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Fork(value = 1, jvmArgsAppend = "--enable-native-access=ALL-UNNAMED")
@Warmup(iterations = 10)
@Measurement(iterations = 10)
public class RoundBenchmark {
    private static final int ROUNDS = 10;

    private final List<Round> rounds = new ArrayList<>();
    private Workload workload;

    @Setup(Level.Trial)
    public void load() throws IOException {
        String model = requiredEnv("LANG_BENCH_MODEL"), input = requiredEnv("LANG_BENCH_INPUT");
        workload = switch (requiredEnv("LANG_BENCH_WORKLOAD")) {
            case "detection" -> new PhotoDetector(model, input);
            case "generation" -> new TextGenerator(model, input);
            case String other -> throw new IllegalArgumentException("unknown workload " + other);
        };
    }

    @Benchmark
    public Round round() throws IOException {
        Round round = workload.runRound(rounds.size() % ROUNDS);
        rounds.add(round);
        return round;
    }

    @TearDown(Level.Trial)
    public void writeTrace() throws IOException {
        long peakKb = peakMemoryKb();
        String all = rounds.stream().map(RoundBenchmark::json).collect(Collectors.joining(","));
        Files.writeString(Path.of(requiredEnv("LANG_BENCH_TRACE")),
                "{\"peak_memory_kb\":" + peakKb + ",\"rounds\":[" + all + "]}");
    }

    private static String json(Round round) {
        return "{\"started_at_ms\":" + round.startedAtMs()
                + ",\"item_ns\":" + Arrays.toString(round.itemNs())
                + ",\"engine_ns\":" + Arrays.toString(round.engineNs())
                + ",\"output\":" + Arrays.toString(round.output()) + "}";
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
