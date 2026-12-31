"""Usage: tokens.py <model> <kernel> <steps>

Prints the token ids on line 1 and the final logits on line 2.
"""

import sys

from model import Model

_, path, kernel, steps = sys.argv
if kernel != "plain":
    sys.exit("Python runs the plain kernel only")
model = Model(path)
print(*model.generate(int(steps)).tokens)
print(*model.logits)
