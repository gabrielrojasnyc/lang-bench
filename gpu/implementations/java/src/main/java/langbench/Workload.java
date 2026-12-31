package langbench;

import java.io.IOException;

interface Workload {
    Round runRound(int round) throws IOException;
}
