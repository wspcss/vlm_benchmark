#!/usr/bin/env python3
"""
Task manager scene generator for Part 1 and Part 2 test cases.

Generates a synthetic Windows or Linux task manager window showing:
- CPU percentage
- Memory percentage
- Disk usage
- Network activity
- List of processes with resource columns
"""

from PIL import Image, ImageDraw
from common import (
    canvas, save, draw_window, draw_button,
    get_font, THEME_WINDOWS, THEME_LINUX
)


def draw_task_manager_content(draw, rect, processes=None, stats=None,
                               style="windows"):
    """Draw task manager content: stats + process list."""
    x, y, w, h = rect
    padding = 12

    theme = THEME_WINDOWS if style == "windows" else THEME_LINUX

    # Clear content area
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=theme["window_bg"])

    font = get_font(size=12)
    font_mono = get_font(size=12, mono=True)

    # Default stats
    if stats is None:
        stats = {"cpu": 54, "memory": 39, "disk": 6, "network": (0, 0)}

    # Draw stats bar (top section)
    stats_y = y + padding
    stats_h = 80

    draw.rectangle([x + padding, stats_y, x + w - padding - 1, stats_y + stats_h - 1],
                  fill="#f8f9fa", outline=theme["border"])

    # CPU
    draw.text((x + padding + 10, stats_y + 10), "CPU:",
              fill=theme["text"], font=font)
    draw.text((x + padding + 50, stats_y + 10),
              f"{stats['cpu']}%", fill=theme["text"], font=font)
    # CPU bar
    bar_w = 150
    draw.rectangle([x + padding + 120, stats_y + 14,
                   x + padding + 120 + bar_w - 1, stats_y + 24],
                  fill="#e9ecef", outline=None)
    draw.rectangle([x + padding + 120, stats_y + 14,
                   x + padding + 120 + int(bar_w * stats['cpu'] / 100) - 1,
                   stats_y + 24], fill="#28a745", outline=None)

    # Memory
    mem_y = stats_y + 30
    draw.text((x + padding + 10, mem_y), "Memory:",
              fill=theme["text"], font=font)
    draw.text((x + padding + 70, mem_y),
              f"{stats['memory']}%", fill=theme["text"], font=font)
    draw.rectangle([x + padding + 120, mem_y + 4,
                   x + padding + 120 + bar_w - 1, mem_y + 14],
                  fill="#e9ecef", outline=None)
    draw.rectangle([x + padding + 120, mem_y + 4,
                   x + padding + 120 + int(bar_w * stats['memory'] / 100) - 1,
                   mem_y + 14], fill="#0078d7", outline=None)

    # Disk
    disk_y = stats_y + 50
    draw.text((x + padding + 10, disk_y), "Disk 0 (C:):",
              fill=theme["text"], font=font)
    draw.text((x + padding + 100, disk_y),
              f"{stats['disk']}%", fill=theme["text"], font=font)

    # Network
    net_y = stats_y + 70
    send, recv = stats["network"]
    draw.text((x + padding + 10, net_y), "Ethernet:",
              fill=theme["text"], font=font)
    draw.text((x + padding + 80, net_y),
              f"S: {send} Kbps  R: {recv} Kbps", fill=theme["text"], font=font)

    # Process list (bottom section)
    list_y = stats_y + stats_h + padding

    # Header
    header_y = list_y
    col_widths = [200, 100, 80, 80, 80]
    col_headers = ["Name", "CPU", "Memory", "Disk", "Network"]
    col_x = x + padding

    draw.rectangle([x + padding, header_y, x + w - padding - 1, header_y + 24 - 1],
                  fill="#e9ecef", outline=theme["border"])

    for i, (hdr, cw) in enumerate(zip(col_headers, col_widths)):
        draw.text((col_x + 5, header_y + 4), hdr, fill=theme["text"], font=font)
        col_x += cw

    # Processes
    if processes is None:
        processes = [
            ("System", 2, 0.1, 0, 0),
            ("python3", 15, 3.2, 0.5, 0.1),
            ("chrome", 25, 8.5, 1.2, 2.3),
            ("code", 12, 4.1, 0.8, 0),
            ("Terminal", 8, 1.5, 0.2, 0),
        ]

    row_h = 24
    for i, proc in enumerate(processes[:8]):  # Max 8 rows
        row_y = header_y + 24 + i * row_h
        if row_y + row_h > y + h - padding:
            break

        col_x = x + padding
        for j, (val, cw) in enumerate(zip(proc, col_widths)):
            if j == 0:
                draw.text((col_x + 5, row_y + 4), str(val),
                          fill=theme["text"], font=font)
            else:
                draw.text((col_x + 5, row_y + 4), f"{val}",
                          fill=theme["text"], font=font_mono)
            col_x += cw


def generate_task_manager(output_path, title="Task Manager",
                          stats=None, processes=None, style="windows",
                          window_rect=(200, 100, 900, 600)):
    """Generate a task manager window.

    output_path: where to save the PNG.
    title: window title.
    stats: dict with cpu, memory, disk, network (send, recv).
    processes: list of (name, cpu, memory, disk, network) tuples.
    style: "windows" or "linux".
    window_rect: (x, y, w, h).
    """
    img, draw = canvas()

    def content(d, rect):
        draw_task_manager_content(d, rect, processes, stats, style)

    theme = THEME_WINDOWS if style == "windows" else THEME_LINUX
    draw_window(draw, window_rect, title, theme, content_func=content)

    save(img, output_path)


if __name__ == "__main__":
    # Windows task manager
    generate_task_manager("images/synth/taskmgr_win_01.png",
                          title="Task Manager",
                          stats={"cpu": 54, "memory": 39, "disk": 6, "network": (0, 0)},
                          style="windows")

    # Linux system monitor
    generate_task_manager("images/synth/taskmgr_linux_01.png",
                          title="System Monitor",
                          stats={"cpu": 28, "memory": 52, "disk": 12, "network": (125, 450)},
                          style="linux")

    # High CPU variant
    generate_task_manager("images/synth/taskmgr_win_02.png",
                          title="Task Manager",
                          stats={"cpu": 92, "memory": 67, "disk": 15, "network": (1500, 800)},
                          style="windows")

    print("\n✅ Generated 3 task manager samples")
