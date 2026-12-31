// Usage: tokens <model> <kernel> <steps>
// Prints the token ids on line 1 and the final logits on line 2.
import { parseKernel } from './matrix.ts'
import { Model } from './model.ts'

const [path, kernel, steps] = process.argv.slice(2)
if (!path || !kernel || !steps) throw new Error('usage: tokens <model> <kernel> <steps>')

const model = new Model(path, parseKernel(kernel))
console.log(model.generate(Number(steps)).tokens.join(' '))
console.log(model.logits.join(' '))
