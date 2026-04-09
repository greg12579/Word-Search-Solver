"""
Word Search Solver CLI — auto-detects grid and word bank from an image,
solves the puzzle, and renders a clean answer key with colored ellipses.
"""

import argparse
import json
import math
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytesseract

from search import Searcher

# Configure Tesseract path (Windows)
if os.path.exists(r'C:\Program Files\Tesseract-OCR\tesseract.exe'):
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# 10 visually distinct colors (RGB for PIL)
COLORS_RGB = [
    (220, 40, 40),     # Red
    (30, 80, 220),     # Blue
    (20, 160, 20),     # Green
    (230, 140, 20),    # Orange
    (140, 20, 140),    # Purple
    (0, 180, 180),     # Teal
    (220, 40, 160),    # Deep Pink
    (140, 80, 30),     # Brown
    (200, 180, 0),     # Gold
    (0, 128, 128),     # Dark Teal
]

TESSERACT_CONFIG = '--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'


def parse_args():
    p = argparse.ArgumentParser(
        description="Solve a word search puzzle from an image.",
        epilog="Examples:\n"
               "  Auto mode:   python solve_wordsearch.py --image puzzle.jpg\n"
               "  With words:  python solve_wordsearch.py --image puzzle.jpg --words APPLE,BANANA\n"
               "  Manual mode: python solve_wordsearch.py --image puzzle.jpg --grid '[[...]]' --words A,B --region 50,50,500,500",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, help="Path to the word search image")
    p.add_argument("--grid", default=None, help="Manual: 2D grid as JSON (skips auto-detect)")
    p.add_argument("--words", default=None, help="Comma-separated word list (skips word bank OCR)")
    p.add_argument("--region", default=None, help="Manual: grid pixel bounds as x1,y1,x2,y2")
    p.add_argument("--output", default=None, help="Output path (default: <input>_solved.png)")
    p.add_argument("--overlay", action="store_true", help="Draw on original image instead of clean render")
    return p.parse_args()


# ---------------------------------------------------------------------------
# OCR / Auto-detection
# ---------------------------------------------------------------------------

def preprocess(img):
    """Denoise and threshold a photo for OCR."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=20)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def ocr_text_blocks(binary):
    """Run Tesseract and return text blocks with bounding boxes."""
    data = pytesseract.image_to_data(
        binary, config=TESSERACT_CONFIG, output_type=pytesseract.Output.DICT)

    blocks = []
    for i in range(len(data['text'])):
        t = data['text'][i].strip()
        if t:
            blocks.append({
                'text': t.upper(),
                'left': data['left'][i],
                'top': data['top'][i],
                'width': data['width'][i],
                'height': data['height'][i],
                'center_y': data['top'][i] + data['height'][i] / 2,
            })
    return blocks


def _merge_row_fragments(blocks, y_tolerance=25):
    """Group nearby blocks into rows and concatenate their text.

    Tesseract sometimes splits a grid row into many small fragments.
    This merges fragments at similar Y positions into single row entries.
    """
    if not blocks:
        return []

    sorted_blocks = sorted(blocks, key=lambda b: b['center_y'])
    rows = []
    current = [sorted_blocks[0]]

    for b in sorted_blocks[1:]:
        if b['center_y'] - current[-1]['center_y'] < y_tolerance:
            current.append(b)
        else:
            rows.append(current)
            current = [b]
    rows.append(current)

    merged = []
    for row_blocks in rows:
        row_blocks.sort(key=lambda b: b['left'])
        text = ''.join(b['text'] for b in row_blocks)
        left = row_blocks[0]['left']
        right = max(b['left'] + b['width'] for b in row_blocks)
        merged.append({
            'text': text.upper(),
            'left': left,
            'top': min(b['top'] for b in row_blocks),
            'width': right - left,
            'height': max(b['height'] for b in row_blocks),
            'center_y': sum(b['center_y'] for b in row_blocks) / len(row_blocks),
        })
    return merged


def detect_grid(blocks):
    """Identify grid rows from OCR text blocks.

    First merges fragments into rows, then filters by width and spacing
    to find the grid.  Returns (grid_2d, grid_blocks) or (None, None).
    """
    from collections import Counter

    # Merge fragments that are on the same line
    merged = _merge_row_fragments(blocks)

    # Only consider rows with enough characters
    long_rows = [r for r in merged if len(r['text']) >= 8]
    if len(long_rows) < 5:
        return None, None

    # Grid rows have similar width — find the dominant width cluster
    long_rows.sort(key=lambda r: r['width'])
    widths = [r['width'] for r in long_rows]

    # Use width to filter: grid rows are typically the widest consistent group
    # (wider than word bank words but narrower than full-page title)
    median_w = widths[len(widths) // 2]
    candidates = [r for r in long_rows
                  if abs(r['width'] - median_w) < median_w * 0.25]

    if len(candidates) < 5:
        return None, None

    # Sort by Y
    candidates.sort(key=lambda r: r['center_y'])

    # Compute expected row spacing from the middle rows (most reliable)
    if len(candidates) >= 4:
        mid = len(candidates) // 2
        spacings = [candidates[i+1]['center_y'] - candidates[i]['center_y']
                    for i in range(max(0, mid-2), min(len(candidates)-1, mid+2))]
        avg_spacing = sum(spacings) / len(spacings) if spacings else 50
    else:
        avg_spacing = 50

    # Keep only rows with consistent spacing
    # First pass: find true grid spacing from the densest cluster
    all_spacings = [candidates[i+1]['center_y'] - candidates[i]['center_y']
                    for i in range(len(candidates) - 1)]
    if not all_spacings:
        return None, None

    # The true grid spacing is the most common spacing (within 20% tolerance)
    all_spacings_sorted = sorted(all_spacings)
    grid_spacing = all_spacings_sorted[len(all_spacings_sorted) // 2]  # median

    # Build the largest cluster of evenly-spaced rows
    best_cluster = []
    for start_idx in range(len(candidates)):
        cluster = [candidates[start_idx]]
        for j in range(start_idx + 1, len(candidates)):
            gap = candidates[j]['center_y'] - cluster[-1]['center_y']
            ratio = gap / grid_spacing if grid_spacing > 0 else 999
            if 0.65 < ratio < 1.5:
                cluster.append(candidates[j])
            elif ratio >= 1.5:
                # Large gap — skip (might be title-to-grid gap)
                continue
        if len(cluster) > len(best_cluster):
            best_cluster = cluster
    candidates = best_cluster

    if len(candidates) < 5:
        return None, None

    # Determine target column count — mode of character lengths
    char_counts = Counter(len(r['text']) for r in candidates)
    target_len = char_counts.most_common(1)[0][0]

    # Build 2D grid — normalize each row to target_len
    grid = []
    for b in candidates:
        row_text = b['text'].upper()
        row = list(row_text[:target_len])
        while len(row) < target_len:
            row.append('?')
        grid.append(row)

    return grid, candidates


def detect_wordbank(blocks, grid_blocks):
    """Extract word list from non-grid text blocks."""
    grid_texts = set(b['text'] for b in grid_blocks)

    # Grid bounding box
    grid_top = min(b['top'] for b in grid_blocks)
    grid_bottom = max(b['top'] + b['height'] for b in grid_blocks)
    grid_left = min(b['left'] for b in grid_blocks)
    grid_right = max(b['left'] + b['width'] for b in grid_blocks)
    grid_width = grid_right - grid_left

    words = []
    for b in blocks:
        t = b['text'].strip().upper()
        # Skip if it's a grid row
        if t in grid_texts:
            continue
        # Word bank words are 3-15 chars, all alpha
        if len(t) < 3 or len(t) > 15 or not t.isalpha():
            continue
        # Skip title-like text (very wide blocks relative to their text length)
        if b['width'] > grid_width * 0.5 and len(t) > 15:
            continue
        # Skip blocks that overlap the grid vertically (likely fragments)
        if grid_top < b['center_y'] < grid_bottom:
            continue
        words.append(t)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for w in words:
        if w not in seen:
            seen.add(w)
            unique.append(w)

    return unique


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------

def solve_puzzle(grid, words):
    """Find all words in the grid. Returns (found_list, missing_list).

    found_list entries: (word, FoundSearch, color_rgb)
    """
    searcher = Searcher(grid)
    found, missing = [], []

    for i, word in enumerate(words):
        results = searcher.search(word)
        if results:
            color = COLORS_RGB[i % len(COLORS_RGB)]
            found.append((word, results[0], color))
        else:
            missing.append(word)

    return found, missing


# ---------------------------------------------------------------------------
# Rendering — clean answer key
# ---------------------------------------------------------------------------

def render_answer_key(grid, found, missing, title="Word Search — Answer Key"):
    """Render a clean answer key image from scratch."""
    rows = len(grid)
    cols = len(grid[0])

    cell = 52          # pixels per cell
    margin = 50        # around the grid
    title_h = 55       # title area
    legend_cols = 3    # word legend columns
    total_words = len(found) + len(missing)
    legend_rows = math.ceil(total_words / legend_cols) if total_words else 0
    legend_h = legend_rows * 28 + 40 if legend_rows else 0

    img_w = max(cols * cell + 2 * margin, 500)
    img_h = rows * cell + 2 * margin + title_h + legend_h

    grid_x0 = (img_w - cols * cell) // 2   # center the grid
    grid_y0 = margin + title_h

    # --- Create image with PIL for nice text ---
    pil_img = Image.new('RGB', (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(pil_img)

    # Fonts
    try:
        font_title = ImageFont.truetype("consola.ttf", 26)
        font_grid = ImageFont.truetype("consola.ttf", 28)
        font_legend = ImageFont.truetype("consola.ttf", 16)
    except OSError:
        try:
            font_title = ImageFont.truetype("arial.ttf", 26)
            font_grid = ImageFont.truetype("cour.ttf", 28)
            font_legend = ImageFont.truetype("arial.ttf", 16)
        except OSError:
            font_title = ImageFont.load_default()
            font_grid = font_title
            font_legend = font_title

    # Draw title
    draw.text((img_w // 2, margin // 2 + 10), title,
              fill=(0, 0, 0), font=font_title, anchor='mm')

    # Draw grid letters
    for r in range(rows):
        for c in range(cols):
            cx = grid_x0 + c * cell + cell // 2
            cy = grid_y0 + r * cell + cell // 2
            draw.text((cx, cy), grid[r][c],
                      fill=(40, 40, 40), font=font_grid, anchor='mm')

    # Draw light grid lines
    for r in range(rows + 1):
        y = grid_y0 + r * cell
        draw.line([(grid_x0, y), (grid_x0 + cols * cell, y)], fill=(220, 220, 220))
    for c in range(cols + 1):
        x = grid_x0 + c * cell
        draw.line([(x, grid_y0), (x, grid_y0 + rows * cell)], fill=(220, 220, 220))

    # Draw legend
    if total_words:
        legend_y0 = grid_y0 + rows * cell + 30
        draw.text((img_w // 2, legend_y0 - 10), "Words Found",
                  fill=(80, 80, 80), font=font_legend, anchor='mm')
        legend_col_w = (img_w - 2 * margin) // legend_cols
        all_words = [(w, color, True) for w, _, color in found] + \
                    [(w, (180, 180, 180), False) for w in missing]
        for idx, (word, color, was_found) in enumerate(all_words):
            col_i = idx % legend_cols
            row_i = idx // legend_cols
            lx = margin + col_i * legend_col_w + 10
            ly = legend_y0 + 8 + row_i * 28
            marker = "●" if was_found else "○"
            draw.text((lx, ly), marker, fill=color, font=font_legend)
            draw.text((lx + 18, ly), word, fill=color if was_found else (180, 180, 180),
                      font=font_legend)

    # --- Convert to OpenCV for ellipse drawing ---
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Draw ellipses on overlay for semi-transparency
    overlay = cv_img.copy()
    for word, fs, color in found:
        r, c, dx, dy = fs.r, fs.c, fs.dx, fs.dy
        length = len(word)

        first_x = grid_x0 + c * cell + cell // 2
        first_y = grid_y0 + r * cell + cell // 2
        last_x = grid_x0 + (c + dx * (length - 1)) * cell + cell // 2
        last_y = grid_y0 + (r + dy * (length - 1)) * cell + cell // 2

        cx = (first_x + last_x) // 2
        cy = (first_y + last_y) // 2
        dist = math.hypot(last_x - first_x, last_y - first_y)
        major = int(dist + cell * 1.1) // 2
        minor = int(cell * 0.75) // 2
        angle = math.degrees(math.atan2(last_y - first_y, last_x - first_x))

        bgr = (color[2], color[1], color[0])  # RGB → BGR
        cv2.ellipse(overlay, (cx, cy), (major, minor), angle, 0, 360, bgr, 3)

    cv2.addWeighted(overlay, 0.75, cv_img, 0.25, 0, cv_img)
    return cv_img


# ---------------------------------------------------------------------------
# Legacy overlay mode (draw on original photo)
# ---------------------------------------------------------------------------

def overlay_on_image(image, grid, found, region):
    """Draw ellipses on the original image (legacy mode)."""
    rows = len(grid)
    cols = len(grid[0])
    x1, y1, x2, y2 = region
    cell_w = (x2 - x1) / cols
    cell_h = (y2 - y1) / rows

    overlay = image.copy()
    for word, fs, color in found:
        r, c, dx, dy = fs.r, fs.c, fs.dx, fs.dy
        length = len(word)

        first_px = x1 + (c + 0.5) * cell_w
        first_py = y1 + (r + 0.5) * cell_h
        last_px = x1 + (c + dx * (length - 1) + 0.5) * cell_w
        last_py = y1 + (r + dy * (length - 1) + 0.5) * cell_h

        cx = int((first_px + last_px) / 2)
        cy = int((first_py + last_py) / 2)
        dist = math.hypot(last_px - first_px, last_py - first_py)
        major = int(dist + cell_w * 1.2) // 2
        minor = int(max(cell_h, cell_w) * 0.85) // 2
        angle = math.degrees(math.atan2(last_py - first_py, last_px - first_px))

        bgr = (color[2], color[1], color[0])
        cv2.ellipse(overlay, (cx, cy), (major, minor), angle, 0, 360, bgr, 4)

    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    return image


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: Could not load image '{args.image}'", file=sys.stderr)
        sys.exit(1)

    # --- Determine grid ---
    if args.grid:
        # Manual grid
        grid = json.loads(args.grid)
        grid = [[ch.upper() for ch in row] for row in grid]
        print(f"Grid: {len(grid)}x{len(grid[0])} (manual)")
    else:
        # Auto-detect grid via OCR
        print("Preprocessing image...")
        binary = preprocess(image)
        print("Running OCR...")
        blocks = ocr_text_blocks(binary)
        print(f"  Detected {len(blocks)} text blocks")

        grid, grid_blocks = detect_grid(blocks)
        if grid is None:
            print("Error: Could not auto-detect the word search grid.", file=sys.stderr)
            print("Try providing --grid manually.", file=sys.stderr)
            sys.exit(1)
        print(f"Grid: {len(grid)}x{len(grid[0])} (auto-detected)")

        # Print detected grid for verification
        for i, row in enumerate(grid):
            print(f"  Row {i:2d}: {' '.join(row)}")

    # --- Determine word list ---
    if args.words:
        words = [w.strip().upper() for w in args.words.split(",") if w.strip()]
        print(f"Words: {len(words)} (manual)")
    elif args.grid:
        print("Error: --words required when using manual --grid", file=sys.stderr)
        sys.exit(1)
    else:
        words = detect_wordbank(blocks, grid_blocks)
        if not words:
            print("Error: Could not auto-detect word bank.", file=sys.stderr)
            print("Try providing --words manually.", file=sys.stderr)
            sys.exit(1)
        print(f"Words: {len(words)} (auto-detected): {', '.join(words)}")

    # --- Solve ---
    found, missing = solve_puzzle(grid, words)

    # --- Render output ---
    if args.overlay and args.region:
        region = tuple(int(v) for v in args.region.split(","))
        result = overlay_on_image(image, grid, found, region)
    else:
        result = render_answer_key(grid, found, missing)

    # --- Save ---
    output_path = args.output
    if output_path is None:
        base, _ = os.path.splitext(args.image)
        output_path = f"{base}_solved.png"

    cv2.imwrite(output_path, result)

    # --- Summary ---
    print(f"\nFound {len(found)}/{len(found)+len(missing)} words.")
    if found:
        print(f"  Found: {', '.join(w for w, _, _ in found)}")
    if missing:
        print(f"  Missing: {', '.join(missing)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
