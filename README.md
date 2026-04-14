# Puzzle Solver

Solve word search and crossword puzzles from images. Send in a photo of a puzzle, get back a clean, pixel-perfect answer key.

Built for use with [Claude Code](https://claude.ai/claude-code) — you paste an image, Claude reads and solves it, then runs a script to render the answer.

## What It Does

### Word Search Solver

Takes a word search image and produces an answer key with colored ellipses around each found word.

```bash
# Fully automatic (clean/digital images)
python src/solve_wordsearch.py --image puzzle.jpg

# With manual word list
python src/solve_wordsearch.py --image puzzle.jpg --words "APPLE,BANANA,CHERRY"

# Full manual mode (for photos where OCR struggles)
python src/solve_wordsearch.py \
  --image puzzle.jpg \
  --grid '[["A","P","P","L","E"],["B","A","N","A","N"]]' \
  --words "APPLE,BANANA" \
  --output solved.png
```

**Auto mode:** OCR detects the letter grid and word bank automatically. Works well on clean/printed images.

**Manual mode:** You provide the grid as JSON. Best for phone photos where OCR is unreliable.

The output is a clean rendered image (not an overlay on the original photo), so circles are always pixel-perfect.

### Crossword Solver

Takes a solved crossword grid and renders a filled-in answer key.

```bash
python src/solve_crossword.py \
  --grid '[["C","A","T","#"],["#","#","O","#"],["#","#","P","#"]]' \
  --numbers '{"1":[0,0],"2":[0,2]}' \
  --title "My Crossword - Answer Key" \
  --output answer.png
```

`"#"` marks black cells. Clue numbers are placed in the top-left corner of their cells.

### Claude Code Workflow

The intended workflow with Claude Code:

1. Paste or attach a puzzle image
2. Claude reads the image visually and extracts the grid/clues
3. Claude solves the puzzle (word search algorithm or crossword clue answering)
4. Claude runs the renderer script
5. You get back a clean answer key image

For word searches, the solve + render takes about 2 seconds. The main time cost is Claude reading the image.

## Setup

### 1. Clone and install

```bash
git clone https://github.com/greg12579/Word-Search-Solver.git
cd Word-Search-Solver
pip install numpy opencv-python Pillow pytesseract
```

### 2. Install Tesseract OCR

Required for auto-detect mode (not needed for manual mode).

- **Windows:** Download from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki). Install to `C:\Program Files\Tesseract-OCR\`.
- **macOS:** `brew install tesseract`
- **Linux:** `sudo apt install tesseract-ocr`

### 3. Run

```bash
cd src
python solve_wordsearch.py --image your_puzzle.jpg
python solve_crossword.py --grid '[...]' --numbers '{...}' --output answer.png
```

## Original GUI

The original GUI application by [@seancfong](https://github.com/seancfong) is still available:

```bash
cd src
python main.py
```

This opens a Tkinter window where you can load an image, select the puzzle and word bank areas, and see solutions highlighted on a canvas.

## Credits

- Original Word-Search-Solver by [@seancfong](https://github.com/seancfong)
- CLI solvers and answer key rendering by Claude Code
