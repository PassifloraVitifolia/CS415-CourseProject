"""Drawings for 07_demo.ipynb. There is no model in this file, it only draws the numbers it gets."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

INK, GRAY, GREEN, RED, BLUE = "#14213D", "#8A93A3", "#17855A", "#CC3333", "#2B5C9E"
LIGHT_GRAY, LIGHT_GREEN, LIGHT_RED, LIGHT_BLUE = "#F3F4F6", "#DDF3E8", "#FBDCDC", "#E4EDF9"
plt.rcParams.update({"figure.facecolor": "white", "text.color": INK, "font.size": 15})


def draw_photo(axis, photo, title):
    axis.imshow(photo)
    axis.set_title(title, fontsize=18, fontweight="bold", pad=10)
    axis.axis("off")


def draw_cell(axis, left, top, text, color, light, size=15):
    axis.add_patch(Rectangle((left + 0.02, top + 0.05), 0.96, 0.9, color=light))
    axis.text(left + 0.5, top + 0.5, text, ha="center", va="center", color=color, fontsize=size, fontweight="bold")


def draw_answers(photo, file, scene, objects, present, b0, counts, sceneres, labeled=18):
    """One photo and all objects: the true label, B0, the first guess of SceneRes and its final answer.

    counts: in how many of the labeled training photos of the predicted scene each object appears.
    """
    order = [i for i in range(len(objects)) if present[i]] + [i for i in range(len(objects)) if not present[i]]
    figure, (left, right) = plt.subplots(1, 2, figsize=(17, 9.6), gridspec_kw={"width_ratios": [1, 1.45]})
    draw_photo(left, photo, f"INPUT: {file}")
    right.set_xlim(0, 5)
    right.set_ylim(len(objects) + 2.9, -0.9)
    right.axis("off")
    right.text(4, -0.55, f"SceneRes: scene = {scene}", ha="center", va="center", fontsize=18, fontweight="bold")
    for k, title in enumerate(["TRUE LABEL\nin the photo?", "B0\nanswer", f"first guess:\nin {scene.lower()} photos",
                               "final answer:\n+ this photo"], start=1):
        right.text(k + 0.5, 0.75, title, ha="center", va="center", fontsize=14, fontweight="bold")
    for y, i in enumerate(order):
        top = y + 1.6
        right.text(0.93, top + 0.5, objects[i], ha="right", va="center", color=INK if present[i] else GRAY)
        right.text(1.5, top + 0.5, "yes" if present[i] else "no", ha="center", va="center",
                   color=INK if present[i] else GRAY)
        draw_cell(right, 3, top, f"{counts[i]} of {labeled}", BLUE, LIGHT_BLUE)
        for k, p in [(2, b0), (4, sceneres)]:
            answer = p[i] >= 0.5
            color, light = (RED, LIGHT_RED) if answer != present[i] else (
                (GREEN, LIGHT_GREEN) if present[i] else (GRAY, LIGHT_GRAY))
            draw_cell(right, k, top, f"{'yes' if answer else 'no'}  {percent(p[i])}", color, light)
    for k, p in [(2, b0), (4, sceneres)]:
        correct = int(((p >= 0.5) == present).sum())
        right.text(k + 0.5, len(objects) + 2.25, f"{correct} of {len(objects)}", ha="center", va="center", fontsize=20,
                   fontweight="bold", color=GREEN if correct == len(objects) else RED)
    right.text(1.93, len(objects) + 2.25, "right answers", ha="right", va="center", fontsize=17, fontweight="bold")
    plt.tight_layout()
    plt.show()


def percent(p):
    return ">99%" if p > 0.99 else "<1%" if p < 0.01 else f"{p:.0%}"


def draw_pair(photos, question, first_guess, answers, circle):
    """Two photos of the same scene. The first one contains the object, inside the circle (x, y, radius in pixels).

    first_guess: (text, probability), it is the same for both photos because the scene is the same.
    answers: {name of the model: (probability for the first photo, probability for the second photo)}.
    """
    figure = plt.figure(figsize=(16, 10))
    grid = figure.add_gridspec(2, 3, height_ratios=[1.75, 1], width_ratios=[1, 1, 1], hspace=0.05, wspace=0.05)
    for k, (photo, title) in enumerate(zip(photos, ["photo A, true label: YES", "photo B, true label: NO"]), start=1):
        axis = figure.add_subplot(grid[0, k])
        draw_photo(axis, photo, title)
        if k == 1:
            axis.add_patch(Circle(circle[:2], circle[2], fill=False, color="yellow", linewidth=4))
    text = figure.add_subplot(grid[0, 0])
    text.axis("off")
    text.text(0, 0.55, question, fontsize=24, fontweight="bold", va="center")
    text.text(0, 0.06, "Below: the probability\nof \"yes\"", fontsize=16, va="center")
    table = figure.add_subplot(grid[1, :])
    table.set_xlim(0, 3)
    table.set_ylim(len(answers) + 1.15, 0)
    table.axis("off")
    rows = [(first_guess[0], first_guess[1], first_guess[1], "SAME", BLUE, LIGHT_BLUE)]
    for name, (first, second) in answers.items():
        rows.append((name, first, second) + (("RIGHT", GREEN, LIGHT_GREEN) if first > second else
                                             ("WRONG", RED, LIGHT_RED)))
    for y, (name, first, second, word, color, light) in enumerate(rows):
        top = y + (0.15 if y else 0)
        table.text(0, top + 0.5, name, va="center", fontsize=16, fontweight="bold")
        draw_cell(table, 1, top, percent(first), color, light, size=22)
        draw_cell(table, 2, top, percent(second), color, light, size=22)
        table.text(2, top + 0.5, word, ha="center", va="center", fontsize=15, fontweight="bold", color="white",
                   bbox={"boxstyle": "round,pad=0.45", "color": color})
    plt.show()
