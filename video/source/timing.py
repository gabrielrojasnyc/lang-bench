"""How long each part of the film lasts. Scenes, titles, and sound all follow this one table.

The film is written in story frames. Each row stretches a stretch of story over the seconds it gets on screen."""
FPS = 30
PARTS = [  # story frames, seconds on screen
    (0, 46, 3.0), (46, 75, 1.5),                       # hook, then through the O
    (75, 90, 1.0), (90, 195, 5.5), (195, 270, 5.0),    # CPU: grid, race, result
    (270, 285, 1.0), (285, 375, 5.5), (375, 435, 4.5), # GPU: grid, race, result
    (435, 460, 1.5), (460, 550, 6.0), (550, 615, 4.5), # token: arrive, travel, sliver
    (615, 720, 6.0),                                   # close
]
SECONDS = sum(part[2] for part in PARTS)
FRAMES = round(SECONDS * FPS)


def screen(story):
    """Story frame to seconds on screen."""
    clock = 0.0
    for start, end, seconds in PARTS:
        if story <= end:
            return clock + seconds * (story - start) / (end - start)
        clock += seconds
    return clock


def story(frame):
    """Video frame to story frame."""
    clock = frame / FPS
    for start, end, seconds in PARTS:
        if clock < seconds - 1e-9:
            return start + (end - start) * clock / seconds
        clock -= seconds
    return PARTS[-1][1]


def video_frames(first, last):
    """Every video frame inside a shot, given in story frames."""
    return range(round(screen(first) * FPS), round(screen(last) * FPS))
