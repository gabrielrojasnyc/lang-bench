package langbench;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

/** Finds the C functions of one bridge library. */
final class Bridge {
    private static final Linker LINKER = Linker.nativeLinker();

    private final SymbolLookup symbols;
    private final MethodHandle error;

    Bridge(String name) {
        symbols = SymbolLookup.libraryLookup(Path.of("../../bridge/build/lib" + name + ".so").toAbsolutePath(), Arena.global());
        error = function(name + "_error", ValueLayout.ADDRESS);
    }

    MethodHandle function(String name, MemoryLayout result, MemoryLayout... arguments) {
        return LINKER.downcallHandle(symbols.findOrThrow(name), FunctionDescriptor.of(result, arguments));
    }

    /** Every bridge call reports failure as a negative time. */
    long checked(long engineNs) {
        if (engineNs < 0) throw failure();
        return engineNs;
    }

    MemorySegment checked(MemorySegment handle) {
        if (handle.equals(MemorySegment.NULL)) throw failure();
        return handle;
    }

    private IllegalStateException failure() {
        try {
            MemorySegment message = (MemorySegment) error.invokeExact();
            return new IllegalStateException(message.reinterpret(Long.MAX_VALUE).getString(0));
        } catch (Throwable unexpected) {
            throw new AssertionError(unexpected);
        }
    }
}
