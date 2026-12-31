package langbench;

import java.nio.file.Path;

/** Prints the token ids on line 1 and the final logits on line 2. */
final class Tokens {
    public static void main(String[] args) throws Exception {
        if (args.length != 3) throw new IllegalArgumentException("usage: Tokens <model> <kernel> <steps>");
        Model model = Model.load(Path.of(args[0]), Kernel.parse(args[1]));

        StringBuilder out = new StringBuilder();
        for (int token : model.generate(Integer.parseInt(args[2])).tokens()) out.append(token).append(' ');
        out.append('\n');
        for (float logit : model.logits()) out.append(logit).append(' ');
        System.out.println(out);
    }
}
