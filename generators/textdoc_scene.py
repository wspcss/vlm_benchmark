#!/usr/bin/env python3
"""
Text document scene generator for Part 1 test cases.

Generates a synthetic text editor/document window showing:
- a toolbar (bold, italic, etc.)
- a text area with paragraphs
- a cursor/caret position
"""

from PIL import Image, ImageDraw
from common import (
    canvas, save, draw_window,
    get_font, THEME_WINDOWS
)


def draw_textdoc_content(draw, rect, paragraphs=None, cursor_pos=None,
                          filename="document.txt"):
    """Draw text editor content: toolbar + text area with paragraphs."""
    x, y, w, h = rect
    padding = 10

    # Clear
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=THEME_WINDOWS["window_bg"])

    font_mono = get_font(size=13, mono=True)
    font_ui = get_font(size=12)

    # Toolbar
    toolbar_h = 40
    draw.rectangle([x + padding, y + padding,
                   x + w - padding - 1, y + padding + toolbar_h - 1],
                  fill="#f8f9fa", outline=THEME_WINDOWS["border"])

    # Toolbar buttons
    btn_labels = ["B", "I", "U", "≡"]
    btn_w = 30
    for i, lbl in enumerate(btn_labels):
        btn_x = x + padding + 10 + i * (btn_w + 5)
        btn_y = y + padding + 8
        draw.rectangle([btn_x, btn_y, btn_x + btn_w - 1, btn_y + 24 - 1],
                      fill=THEME_WINDOWS["bg"], outline=THEME_WINDOWS["border"])
        draw.text((btn_x + 10, btn_y + 4), lbl,
                  fill=THEME_WINDOWS["text"], font=font_ui)

    # Filename in toolbar
    draw.text((x + padding + 150, y + padding + 12), filename,
              fill=THEME_WINDOWS["text"], font=font_ui)

    # Text area
    text_y = y + padding + toolbar_h + padding

    if paragraphs is None:
        paragraphs = [
            "This is a sample text document.",
            "It contains multiple paragraphs.",
            "Each paragraph demonstrates text extraction.",
            "The quick brown fox jumps over the lazy dog.",
            "Pack my box with five dozen liquor jugs.",
        ]

    line_h = 20
    for i, para in enumerate(paragraphs):
        para_y = text_y + i * line_h
        if para_y + line_h > y + h - padding:
            break
        draw.text((x + padding, para_y), para,
                  fill=THEME_WINDOWS["text"], font=font_mono)

    # Cursor (caret) - a thin vertical line
    if cursor_pos is not None:
        line_idx, col_idx = cursor_pos
        caret_y = text_y + line_idx * line_h
        caret_x = x + padding + col_idx * 8  # Approximate char width
        draw.rectangle([caret_x, caret_y, caret_x + 1, caret_y + 16],
                      fill=THEME_WINDOWS["text"])


def generate_textdoc(output_path, title="Text Editor", paragraphs=None,
                     cursor_pos=None, filename="document.txt",
                     window_rect=(250, 200, 800, 450)):
    """Generate a text document window.

    output_path: where to save.
    title: window title.
    paragraphs: list of paragraph strings.
    cursor_pos: (line, col) tuple for caret position (None = no caret).
    filename: displayed in toolbar.
    window_rect: (x, y, w, h).
    """
    img, draw = canvas()

    def content(d, rect):
        draw_textdoc_content(d, rect, paragraphs, cursor_pos, filename)

    draw_window(draw, window_rect, title, THEME_WINDOWS, content_func=content)

    save(img, output_path)


if __name__ == "__main__":
    # Standard text doc
    generate_textdoc("images/synth/textdoc_01.png",
                     title="Text Editor",
                     filename="notes.txt")

    # Text doc with cursor at line 2, col 5
    generate_textdoc("images/synth/textdoc_02.png",
                     title="Text Editor",
                     cursor_pos=(2, 5),
                     filename="readme.md")

    # Longer document
    generate_textdoc("images/synth/textdoc_03.png",
                     title="Text Editor",
                     paragraphs=[
                         "Project documentation starts here.",
                         "Introduction to the system architecture.",
                         "Key components include the frontend and backend.",
                         "The database stores user preferences securely.",
                         "Deployment is automated via CI/CD pipeline.",
                         "For questions, contact the team lead.",
                     ],
                     filename="project_plan.txt")

    print("\n✅ Generated 3 text document samples")
