#!/usr/bin/env python3
"""
File manager scene generator for Part 1 test cases.

Generates a synthetic file manager window showing:
- a path bar
- a folder tree on the left
- a file list on the right with names, sizes, dates
"""

from PIL import Image, ImageDraw
from common import (
    canvas, save, draw_window,
    get_font, THEME_WINDOWS
)


def draw_filemanager_content(draw, rect, path=None, folders=None,
                              files=None, sort_by="Name"):
    """Draw file manager content: path bar + folder tree + file list."""
    x, y, w, h = rect
    padding = 10

    # Clear
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=THEME_WINDOWS["window_bg"])

    font = get_font(size=12)
    font_mono = get_font(size=11, mono=True)

    # Path bar
    bar_h = 32
    draw.rectangle([x + padding, y + padding,
                   x + w - padding - 1, y + padding + bar_h - 1],
                  fill="#f8f9fa", outline=THEME_WINDOWS["border"])

    if path is None:
        path = "/home/user/Documents"

    draw.text((x + padding + 10, y + padding + 8), f"📁 {path}",
              fill=THEME_WINDOWS["text"], font=font)

    # Sidebar (folder tree)
    sidebar_w = 220
    sidebar_y = y + padding + bar_h + padding
    draw.rectangle([x + padding, sidebar_y,
                   x + padding + sidebar_w - 1, y + h - padding - 1],
                  fill="#f8f9fa", outline=THEME_WINDOWS["border"])

    if folders is None:
        folders = [
            ("Desktop", True),
            ("Documents", True),
            ("Downloads", False),
            ("Pictures", False),
            ("Projects", True),
        ]

    folder_y = sidebar_y + 10
    for i, (name, is_expanded) in enumerate(folders):
        fy = folder_y + i * 24
        if fy + 20 > y + h - padding:
            break
        icon = "📂" if is_expanded else "📁"
        draw.text((x + padding + 10, fy), f"{icon} {name}",
                  fill=THEME_WINDOWS["text"], font=font)

    # File list pane
    list_x = x + padding + sidebar_w + padding
    list_w = w - sidebar_w - 3 * padding
    list_y = sidebar_y

    # Column headers
    col_y = list_y
    col_h = 24
    draw.rectangle([list_x, col_y, list_x + list_w - 1, col_y + col_h - 1],
                  fill="#e9ecef", outline=THEME_WINDOWS["border"])

    col_widths = [list_w - 300, 80, 100]
    col_headers = [f"Name {'▼' if sort_by == 'Name' else ''}",
                   f"Size {'▼' if sort_by == 'Size' else ''}",
                   "Date modified"]
    cx = list_x + 10
    for hdr, cw in zip(col_headers, col_widths):
        draw.text((cx, col_y + 4), hdr, fill=THEME_WINDOWS["text"], font=font)
        cx += cw

    # File rows
    if files is None:
        files = [
            ("project_plan.txt", "12 KB", "2024-06-28"),
            ("budget.csv", "8 KB", "2024-06-27"),
            ("presentation.pptx", "2.5 MB", "2024-06-26"),
            ("screenshot.png", "1.2 MB", "2024-06-29"),
            ("notes.md", "4 KB", "2024-06-29"),
            ("backup.zip", "145 MB", "2024-06-25"),
        ]

    row_h = 24
    file_y = col_y + col_h
    for i, (name, size, date) in enumerate(files):
        fy = file_y + i * row_h
        if fy + row_h > y + h - padding:
            break

        cx = list_x + 10
        # Name
        icon = "📄" if name.endswith((".txt", ".md", ".csv")) else "🖼️"
        draw.text((cx, fy + 4), f"{icon} {name}",
                  fill=THEME_WINDOWS["text"], font=font)
        cx += col_widths[0]
        # Size
        draw.text((cx, fy + 4), size, fill=THEME_WINDOWS["text"], font=font_mono)
        cx += col_widths[1]
        # Date
        draw.text((cx, fy + 4), date, fill=THEME_WINDOWS["text"], font=font_mono)


def generate_filemanager(output_path, title="File Explorer", path=None,
                          folders=None, files=None, sort_by="Name",
                          window_rect=(200, 150, 1000, 600)):
    """Generate a file manager window.

    output_path: where to save.
    title: window title.
    path: display path for the path bar.
    folders: list of (name, is_expanded) tuples for sidebar.
    files: list of (name, size, date) tuples.
    sort_by: "Name" or "Size" (shows arrow indicator).
    window_rect: (x, y, w, h).
    """
    img, draw = canvas()

    def content(d, rect):
        draw_filemanager_content(d, rect, path, folders, files, sort_by)

    draw_window(draw, window_rect, title, THEME_WINDOWS, content_func=content)

    save(img, output_path)


if __name__ == "__main__":
    # Standard file manager
    generate_filemanager("images/synth/filemgr_01.png",
                        title="File Explorer",
                        path="/home/user/Documents")

    # Sorted by size
    generate_filemanager("images/synth/filemgr_02.png",
                        title="File Explorer",
                        files=[
                            ("backup.zip", "145 MB", "2024-06-25"),
                            ("presentation.pptx", "2.5 MB", "2024-06-26"),
                            ("screenshot.png", "1.2 MB", "2024-06-29"),
                            ("project_plan.txt", "12 KB", "2024-06-28"),
                            ("notes.md", "4 KB", "2024-06-29"),
                            ("budget.csv", "8 KB", "2024-06-27"),
                        ],
                        sort_by="Size")

    # Different path
    generate_filemanager("images/synth/filemgr_03.png",
                        title="File Explorer",
                        path="/home/user/Downloads",
                        folders=[
                            ("Apps", False),
                            ("Documents", False),
                            ("Pictures", False),
                        ])

    print("\n✅ Generated 3 file manager samples")
