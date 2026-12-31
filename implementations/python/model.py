"""A Llama-style model on one thread with nothing but the standard library.

Matrices are lists of rows. Python floats are 64-bit, so intermediates carry more precision than in the
other languages. The tokens still have to match.
"""

import math
import struct
import time
from array import array
from dataclasses import dataclass

BOS_TOKEN = 1
NORM_EPSILON = 1e-5

type Vector = list[float]
type Matrix = list[Vector]


@dataclass(slots=True)
class Layer:
    query: Matrix
    key: Matrix
    value: Matrix
    output: Matrix
    gate: Matrix
    down: Matrix
    up: Matrix
    attention_norm: Vector
    feed_forward_norm: Vector
    # One entry per past token, split by head.
    keys: list[list[Vector]]
    values: list[list[Vector]]


@dataclass(slots=True)
class Generation:
    tokens: list[int]
    token_ns: list[int]


class Model:
    def __init__(self, path: str) -> None:
        with open(path, "rb") as file:
            dim, hidden_dim, layers, heads, kv_heads, signed_vocab, context = struct.unpack("<7i", file.read(28))
            vocab = abs(signed_vocab)
            self.heads = heads
            self.heads_per_kv = heads // kv_heads
            self.head_size = dim // heads
            kv_dim = self.head_size * kv_heads

            def vector(length: int) -> Vector:
                values = array("f")
                values.fromfile(file, length)
                return values.tolist()

            def matrix(rows: int, cols: int) -> Matrix:
                return [vector(cols) for _ in range(rows)]

            def matrices(rows: int, cols: int) -> list[Matrix]:
                return [matrix(rows, cols) for _ in range(layers)]

            self.embedding = matrix(vocab, dim)
            attention_norms = matrix(layers, dim)
            queries = matrices(dim, dim)
            keys = matrices(kv_dim, dim)
            values = matrices(kv_dim, dim)
            outputs = matrices(dim, dim)
            feed_forward_norms = matrix(layers, dim)
            gates = matrices(hidden_dim, dim)
            downs = matrices(dim, hidden_dim)
            ups = matrices(hidden_dim, dim)
            self.final_norm = vector(dim)
            vector(context * self.head_size)  # unused precomputed rotations
            self.classifier = self.embedding if signed_vocab > 0 else matrix(vocab, dim)

        self.layers = [
            Layer(*tensors, keys=[], values=[])
            for tensors in zip(
                queries, keys, values, outputs, gates, downs, ups, attention_norms, feed_forward_norms, strict=True
            )
        ]
        self.rotations = [
            [
                (math.cos(angle), math.sin(angle))
                for pair in range(self.head_size // 2)
                for angle in [position / 10000 ** (2 * pair / self.head_size)]
            ]
            for position in range(context)
        ]
        self.logits: Vector = []

    def generate(self, steps: int) -> Generation:
        """Greedy decoding from the BOS token."""
        for layer in self.layers:
            layer.keys.clear()
            layer.values.clear()
        generation = Generation([], [])
        token = BOS_TOKEN
        for position in range(steps):
            start = time.perf_counter_ns()
            self.logits = self.forward(token, position)
            token = self.logits.index(max(self.logits))
            generation.token_ns.append(time.perf_counter_ns() - start)
            generation.tokens.append(token)
        return generation

    def forward(self, token: int, position: int) -> Vector:
        x = self.embedding[token]
        for layer in self.layers:
            x = add(x, self.attend(layer, rms_norm(x, layer.attention_norm), position))
            x = add(x, feed_forward(layer, rms_norm(x, layer.feed_forward_norm)))
        return multiply(self.classifier, rms_norm(x, self.final_norm))

    def attend(self, layer: Layer, x: Vector, position: int) -> Vector:
        rotation = self.rotations[position]
        queries = [rotate(head, rotation) for head in self.split(multiply(layer.query, x))]
        layer.keys.append([rotate(head, rotation) for head in self.split(multiply(layer.key, x))])
        layer.values.append(self.split(multiply(layer.value, x)))

        scale = math.sqrt(self.head_size)
        attended: Vector = []
        for head, query in enumerate(queries):
            kv_head = head // self.heads_per_kv
            weights = softmax([dot(query, keys[kv_head]) / scale for keys in layer.keys])
            out = [0.0] * self.head_size
            for weight, values in zip(weights, layer.values):
                out = [y + weight * value for y, value in zip(out, values[kv_head])]
            attended += out
        return multiply(layer.output, attended)

    def split(self, x: Vector) -> list[Vector]:
        return [x[start : start + self.head_size] for start in range(0, len(x), self.head_size)]


def feed_forward(layer: Layer, x: Vector) -> Vector:
    gate = multiply(layer.gate, x)
    up = multiply(layer.up, x)
    return multiply(layer.down, [g * (1 / (1 + math.exp(-g))) * u for g, u in zip(gate, up)])


def multiply(matrix: Matrix, x: Vector) -> Vector:
    out = []
    for row in matrix:
        total = 0.0
        for weight, value in zip(row, x):
            total += weight * value
        out.append(total)
    return out


def dot(a: Vector, b: Vector) -> float:
    total = 0.0
    for left, right in zip(a, b):
        total += left * right
    return total


def add(a: Vector, b: Vector) -> Vector:
    return [left + right for left, right in zip(a, b)]


def rotate(head: Vector, rotation: list[tuple[float, float]]) -> Vector:
    out = []
    for (cos, sin), even, odd in zip(rotation, head[::2], head[1::2]):
        out += (even * cos - odd * sin, even * sin + odd * cos)
    return out


def rms_norm(x: Vector, weight: Vector) -> Vector:
    scale = 1 / math.sqrt(dot(x, x) / len(x) + NORM_EPSILON)
    return [w * (scale * value) for w, value in zip(weight, x)]


def softmax(values: Vector) -> Vector:
    highest = max(values)
    exponentials = [math.exp(value - highest) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]
