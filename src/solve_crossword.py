"""
Crossword Puzzle Answer Key Renderer — takes a solved crossword grid
and clue numbers, renders a clean filled-in answer key image.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BLACK_CELL = "#"
CELL_SIZE = 52
MARGIN = 50
TITLE_H = 55


def parse_args():
    p = argparse.ArgumentParser(
        description="Render a crossword answer key from a solved grid.",
        epilog="Example:\n"
               '  python solve_crossword.py --grid \'[["C","A","T","#"],["#","#","O","N"]]\' '
               '--numbers \'{"1":[0,0],"2":[0,2]}\' --output answer.png',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", required=True,
                   help='Solved grid as JSON 2D array. Letters for answers, "#" for black cells.')
    p.add_argument("--numbers", required=True,
                   help='Clue numbers as JSON: {"1":[row,col], "2":[row,col], ...}')
    p.add_argument("--title", default="Crossword \u2014 Answer Key",
                   help="Title text (default: Crossword — Answer Key)")
    p.add_argument("--output", required=True, help="Output image path")
    return p.parse_args()


def load_fonts():
    """Load fonts with fallbacks."""
    fonts = {}
    for name, size, fallbacks in [
        ("title", 26, ["consola.ttf", "arial.ttf"]),
        ("letter", 28, ["consola.ttf", "cour.ttf", "arial.ttf"]),
        ("number", 13, ["consola.ttf", "arial.ttf"]),
    ]:
        font = None
        for ttf in fallbacks:
            try:
                font = ImageFont.truetype(ttf, size)
                break
            except OSError:
                continue
        if font is None:
            font = ImageFont.load_default()
        fonts[name] = font
    return fonts


def render_crossword(grid, numbers, title, fonts):
    """Render a filled crossword grid image."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0

    img_w = max(cols * CELL_SIZE + 2 * MARGIN, 400)
    img_h = rows * CELL_SIZE + 2 * MARGIN + TITLE_H

    grid_x0 = (img_w - cols * CELL_SIZE) // 2
    grid_y0 = MARGIN + TITLE_H

    pil_img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(pil_img)

    # Title
    draw.text((img_w // 2, MARGIN // 2 + 10), title,
              fill=(0, 0, 0), font=fonts["title"], anchor="mm")

    # Draw cells
    for r in range(rows):
        for c in range(cols):
            x = grid_x0 + c * CELL_SIZE
            y = grid_y0 + r * CELL_SIZE

            if grid[r][c] == BLACK_CELL:
                # Black cell
                draw.rectangle([x, y, x + CELL_SIZE, y + CELL_SIZE], fill=(30, 30, 30))
            else:
                # White cell with letter
                draw.rectangle([x, y, x + CELL_SIZE, y + CELL_SIZE],
                               fill=(255, 255, 255), outline=(180, 180, 180), width=1)
                # Centered letter
                letter = grid[r][c].upper()
                draw.text((x + CELL_SIZE // 2, y + CELL_SIZE // 2 + 2),
                          letter, fill=(30, 30, 30), font=fonts["letter"], anchor="mm")

    # Draw clue numbers in top-left corner of numbered cells
    for num_str, (r, c) in numbers.items():
        x = grid_x0 + c * CELL_SIZE
        y = grid_y0 + r * CELL_SIZE
        draw.text((x + 4, y + 2), num_str, fill=(100, 100, 100), font=fonts["number"])

    # Draw outer border (thicker)
    draw.rectangle(
        [grid_x0, grid_y0, grid_x0 + cols * CELL_SIZE, grid_y0 + rows * CELL_SIZE],
        outline=(60, 60, 60), width=2)

    # Convert to OpenCV BGR for saving
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return cv_img


def main():
    args = parse_args()

    # Parse grid
    grid = json.loads(args.grid)
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    print(f"Grid: {rows}x{cols}")

    # Parse numbers
    raw_numbers = json.loads(args.numbers)
    numbers = {k: tuple(v) for k, v in raw_numbers.items()}
    print(f"Clue numbers: {len(numbers)}")

    # Render
    fonts = load_fonts()
    result = render_crossword(grid, numbers, args.title, fonts)

    # Save
    cv2.imwrite(args.output, result)
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
