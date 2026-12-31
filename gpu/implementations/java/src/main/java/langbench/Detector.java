package langbench;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;

/** YOLOv8 on the GPU, through the C bridge. */
final class Detector {
    private static final Bridge BRIDGE = new Bridge("detector");
    private static final MethodHandle OPEN = BRIDGE.function("detector_open", ADDRESS, ADDRESS);
    private static final MethodHandle RUN = BRIDGE.function("detector_run", JAVA_LONG, ADDRESS, ADDRESS, ADDRESS);

    private final MemorySegment handle;

    Detector(String modelPath) {
        try (Arena arena = Arena.ofConfined()) {
            handle = BRIDGE.checked((MemorySegment) OPEN.invokeExact(arena.allocateFrom(modelPath)));
        } catch (Throwable error) {
            throw rethrow(error);
        }
    }

    /** Returns the nanoseconds spent inside the engine. */
    long run(MemorySegment pixels, MemorySegment predictions) {
        try {
            return BRIDGE.checked((long) RUN.invokeExact(handle, pixels, predictions));
        } catch (Throwable error) {
            throw rethrow(error);
        }
    }

    private static RuntimeException rethrow(Throwable error) {
        return error instanceof RuntimeException known ? known : new IllegalStateException(error);
    }
}
