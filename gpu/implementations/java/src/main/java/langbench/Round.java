package langbench;

/** One entry per photo or token. Each output prints itself as JSON. */
record Round(long startedAtMs, long[] itemNs, long[] engineNs, Object[] output) {
    Round(int items) {
        this(System.currentTimeMillis(), new long[items], new long[items], new Object[items]);
    }
}
