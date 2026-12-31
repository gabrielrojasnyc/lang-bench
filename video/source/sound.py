"""The soundtrack, synthesized from scratch: python sound.py <output.wav>
Every hit is placed by timing.py, so it lands with the picture."""
import sys
import wave

import numpy as np

from timing import SECONDS, screen

RATE = 48000
rng = np.random.default_rng(7)
mix = np.zeros((int(RATE * SECONDS), 2))


def add(second, sound, volume, pan=0.0):
    start = int(second * RATE)
    sound = sound[: len(mix) - start]
    mix[start:start + len(sound), 0] += sound * volume * (1 - max(0, pan))
    mix[start:start + len(sound), 1] += sound * volume * (1 + min(0, pan))


def clock(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def smoothed(x, width):
    return np.convolve(x, np.ones(width) / width, "same")


def impact():
    t = clock(2.4)
    body = np.sin(2 * np.pi * (34 * t + 9 * (1 - np.exp(-t * 14)))) * np.exp(-t * 2.4)
    crack = smoothed(rng.normal(size=len(t)), 5) * np.exp(-t * 26)
    return np.tanh(body * 1.8 + crack * 0.9)


def kick():
    t = clock(0.32)
    return np.sin(2 * np.pi * (46 * t + 5.5 * (1 - np.exp(-t * 38)))) * np.exp(-t * 11)


def tick(pitch=2600):
    t = clock(0.05)
    return np.sin(2 * np.pi * pitch * t) * np.exp(-t * 110)


def riser(seconds):
    t = clock(seconds)
    noise = rng.normal(size=len(t))
    airy = noise - smoothed(noise, 9)
    return (airy * 0.5 + np.sin(2 * np.pi * (90 * t + 150 * t**2 / seconds)) * 0.4) * (t / seconds) ** 2.6


def bell(pitch):
    t = clock(2.2)
    return sum(np.sin(2 * np.pi * pitch * k * t) * np.exp(-t * (2 + k)) / k for k in (1, 2.01, 3.02))


# a low, slowly breathing drone under everything
t = clock(SECONDS)
drone = sum(np.sin(2 * np.pi * f * t + p) for f, p in ((55, 0), (55.3, 1), (82.4, 2), (110.2, 3)))
drone *= 0.05 * (0.75 + 0.25 * np.sin(2 * np.pi * t / 8)) * np.minimum(1, t * 3) * np.clip((SECONDS - t) / 1.2, 0, 1)
mix += np.stack([drone, np.roll(drone, 400)], 1)

add(0, impact(), 0.5)
add(screen(75) - 3, riser(3), 0.32)
for cut in (75, 270, 435, 615):
    add(screen(cut), impact(), 0.62)
for start, end in ((screen(90), screen(195)), (screen(285), screen(375))):  # the races: a pulse with rising ticks
    for beat in np.arange(start, end - 0.1, 0.5):
        add(beat, kick(), 0.42)
    for i, beat in enumerate(np.arange(start, end, 0.125)):
        add(beat, tick(2200 + 900 * (beat - start) / (end - start)), 0.10, 0.6 * (-1) ** i)
for finish, until, notes in ((195, 270, (220, 330)), (375, 435, (220, 277.2, 330, 440))):
    add(screen(finish), impact(), 0.42)
    for note in notes:
        add(screen(finish), bell(note), 0.10)
    for beat in np.arange(screen(finish) + 2, screen(until) - 0.5, 1.0):  # a slow heartbeat while the result is read
        add(beat, kick(), 0.2)
        add(beat, bell(notes[int(beat * 2) % len(notes)]), 0.04)
add(screen(435) - 1.6, riser(1.6), 0.26)
for beat in np.arange(screen(460), screen(550), 0.085):  # data rushing past inside the token
    add(beat, tick(rng.uniform(900, 4200)), 0.075, rng.uniform(-0.8, 0.8))
for beat in np.arange(screen(460), screen(550), 0.5):
    add(beat, kick(), 0.36)
add(screen(557), bell(880), 0.16)  # the sliver
add(screen(557), bell(1320), 0.09)
add(screen(615) - 2.2, riser(2.2), 0.30)
add(screen(645), impact(), 0.5)
for note in (110, 165, 220, 277.2):
    add(screen(645), bell(note), 0.11)

mix = np.tanh(mix * 1.25)
mix *= 0.84 / np.abs(mix).max()
with wave.open(sys.argv[1], "wb") as out:
    out.setnchannels(2), out.setsampwidth(2), out.setframerate(RATE)
    out.writeframes((mix * 32767).astype("<i2").tobytes())
