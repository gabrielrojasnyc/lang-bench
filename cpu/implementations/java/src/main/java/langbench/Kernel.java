package langbench;

public enum Kernel {
    PLAIN,
    VECTORIZABLE;

    public static Kernel parse(String name) {
        return switch (name) {
            case "plain" -> PLAIN;
            case "vectorizable" -> VECTORIZABLE;
            default -> throw new IllegalArgumentException("unknown kernel: " + name);
        };
    }
}
