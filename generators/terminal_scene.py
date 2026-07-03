#!/usr/bin/env python3
"""
Terminal scene generator for Part 1 and Part 3 test cases.

Generates a synthetic terminal/shell window with:
- a prompt line (user@host:~$)
- typed command output
- optional status/progress text
- monospace font, dark theme
"""

from PIL import Image, ImageDraw
from common import (
    canvas, save, draw_window,
    get_font, THEME_TERMINAL, THEME_WINDOWS
)


def draw_terminal_content(draw, rect, lines, prompt_line="user@host:~$"):
    """Draw terminal content: a prompt + command + output lines."""
    x, y, w, h = rect
    padding = 10

    # Clear content area to terminal bg
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=THEME_TERMINAL["bg"])

    font = get_font(size=14, mono=True)
    line_height = 18

    # Draw prompt line
    draw.text((x + padding, y + padding),
              f"{THEME_TERMINAL['prompt']}{prompt_line}",
              fill=THEME_TERMINAL["prompt"], font=font)

    # Draw output lines
    for i, line in enumerate(lines):
        line_y = y + padding + line_height * (i + 1)
        draw.text((x + padding, line_y),
                  line, fill=THEME_TERMINAL["text"], font=font)


def generate_terminal(output_path, title="Terminal", lines=None,
                      prompt_line="user@host:~$", window_rect=(100, 100, 800, 500)):
    """Generate a terminal window screenshot.

    output_path: where to save the PNG.
    title: window title (default: "Terminal").
    lines: list of output lines to display (default: a simple command output).
    prompt_line: the shell prompt text.
    window_rect: (x, y, w, h) for the window.
    """
    if lines is None:
        lines = [
            "sudo apt update",
            "Hit:1 http://archive.ubuntu.com/ubuntu noble InRelease",
            "Get:2 http://security.ubuntu.com/ubuntu noble-security InRelease",
            "Reading package lists... Done",
        ]

    img, draw = canvas()

    def content(d, rect):
        draw_terminal_content(d, rect, lines, prompt_line)

    draw_window(draw, window_rect, title, THEME_WINDOWS, content_func=content)

    save(img, output_path)


if __name__ == "__main__":
    # Generate a few sample terminals for Part 1
    generate_terminal("images/synth/term_01.png",
                     lines=["sudo apt update", "Reading package lists... Done"],
                     prompt_line="user@host:~$")

    generate_terminal("images/synth/term_02.png",
                     lines=["git clone https://github.com/example/repo.git",
                            "Cloning into 'repo'...",
                            "remote: Enumerating objects: 150, done."],
                     prompt_line="dev@vm:~/projects$")

    generate_terminal("images/synth/term_03.png",
                     lines=["wget https://example.com/file.zip",
                            "--2024-06-29 12:34:56--  https://example.com/file.zip",
                            "Length: 102400 (100K) [application/zip]",
                            "Saving to: 'file.zip'",
                            "file.zip            100%[===================>] 102.4K  --.-KB/s    in 0.001s",
                            "2024-06-29 12:34:56 (102 MB/s) - 'file.zip' saved [102400/102400]"],
                     prompt_line="user@host:~/Downloads$")

    print("\n✅ Generated 3 terminal samples")
