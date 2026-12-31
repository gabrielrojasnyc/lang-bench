package langbench;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;

/** Qwen3 on the GPU, through the C bridge. */
final class Generator {
    private static final Bridge BRIDGE = new Bridge("generator");
    private static final MethodHandle OPEN = BRIDGE.function("generator_open", ADDRESS, ADDRESS, JAVA_INT);
    private static final MethodHandle VOCABULARY = BRIDGE.function("generator_vocabulary", JAVA_INT, ADDRESS);
    private static final MethodHandle PROMPT =
            BRIDGE.function("generator_prompt", JAVA_LONG, ADDRESS, ADDRESS, JAVA_INT, ADDRESS);
    private static final MethodHandle NEXT = BRIDGE.function("generator_next", JAVA_LONG, ADDRESS, JAVA_INT, ADDRESS);

    private final MemorySegment handle;

    Generator(String modelPath, int maxTokens) {
        try (Arena arena = Arena.ofConfined()) {
            handle = BRIDGE.checked((MemorySegment) OPEN.invokeExact(arena.allocateFrom(modelPath), maxTokens));
        } catch (Throwable error) {
            throw rethrow(error);
        }
    }

    int vocabulary() {
        try {
            return (int) VOCABULARY.invokeExact(handle);
        } catch (Throwable error) {
            throw rethrow(error);
        }
    }

    /** Returns the nanoseconds spent inside the engine. */
    long prompt(MemorySegment tokens, MemorySegment scores) {
        try {
            int count = (int) (tokens.byteSize() / Integer.BYTES);
            return BRIDGE.checked((long) PROMPT.invokeExact(handle, tokens, count, scores));
        } catch (Throwable error) {
            throw rethrow(error);
        }
    }

    /** Returns the nanoseconds spent inside the engine. */
    long next(int token, MemorySegment scores) {
        try {
            return BRIDGE.checked((long) NEXT.invokeExact(handle, token, scores));
        } catch (Throwable error) {
            throw rethrow(error);
        }
    }

    private static RuntimeException rethrow(Throwable error) {
        return error instanceof RuntimeException known ? known : new IllegalStateException(error);
    }
}
