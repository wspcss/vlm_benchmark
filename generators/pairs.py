#!/usr/bin/env python3
"""
Before/after pair generators for Part 2 change detection.

Each function takes a scene and renders two images: `before` and `after`,
where `after` has a single controlled delta. Deltas per the user's spec:
- trivial: caret blink, seconds ticking
- meaningful: notification toast, new command-line text, dashboard metric update
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageDraw
from common import (
    canvas, save, draw_window, draw_textfield, draw_button,
    get_font, THEME_WINDOWS, THEME_LINUX, THEME_TERMINAL
)


# --- CARET BLINK (trivial) -------------------------------------------------

def pair_caret_blink(output_before, output_after, text="sample command"):
    """Terminal with caret blink (cursor appears/disappears). Trivial delta."""
    img, draw = canvas()

    # Common terminal content
    lines = [text]
    window_rect = (400, 200, 600, 400)

    def content(d, rect):
        x, y, w, h = rect
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=THEME_TERMINAL["bg"])
        font = get_font(size=14, mono=True)
        d.text((x + 10, y + 10), f"{THEME_TERMINAL['prompt']}user@host:~$",
               fill=THEME_TERMINAL['prompt'], font=font)
        d.text((x + 10, y + 28), lines[0], fill=THEME_TERMINAL['text'], font=font)

    draw_window(draw, window_rect, "Terminal", THEME_WINDOWS, content_func=content)

    # BEFORE: caret visible
    font_mono = get_font(size=14, mono=True)
    draw.rectangle([410 + len("user@host:~$ ") * 8 + 10, 228,
                   411 + len("user@host:~$ ") * 8 + 10, 228 + 16],
                  fill=THEME_TERMINAL["text"])
    save(img, output_before)

    # AFTER: caret invisible (blinked off)
    img2, draw2 = canvas()
    def content2(d, rect):
        x, y, w, h = rect
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=THEME_TERMINAL["bg"])
        d.text((x + 10, y + 10), f"{THEME_TERMINAL['prompt']}user@host:~$",
               fill=THEME_TERMINAL['prompt'], font=font_mono)
        d.text((x + 10, y + 28), lines[0], fill=THEME_TERMINAL['text'], font=font_mono)
    draw_window(draw2, window_rect, "Terminal", THEME_WINDOWS, content_func=content2)
    save(img2, output_after)


# --- SECONDS TICKING (trivial) ----------------------------------------------

def pair_clock_tick(output_before, output_after, seconds_before=15, seconds_after=16):
    """Login screen with clock seconds ticking. Trivial delta."""
    img, draw = canvas(bg_color="#0078d7")

    # Common login box
    center_x, center_y = 1920//2, 1080//2
    box_w, box_h = 360, 220
    x = center_x - box_w//2
    y = center_y - box_h//2

    # Shadow & box
    draw.rectangle([x + 4, y + 4, x + box_w + 3, y + box_h + 3], fill="#00000040")
    draw.rectangle([x, y, x + box_w - 1, y + box_h - 1],
                  fill="#ffffff", outline=THEME_WINDOWS["border"])

    # Title
    font_title = get_font(size=18, bold=True)
    draw.text((x + box_w//2 - 30, y + 20), "Welcome",
              fill=THEME_WINDOWS["text"], font=font_title)

    # Username field
    field_w, field_h = 200, 32
    draw_textfield(draw, (x + box_w//2 - field_w//2, y + 60, field_w, field_h),
                   "Administrator")
    draw_textfield(draw, (x + box_w//2 - field_w//2, y + 60 + field_h + 16, field_w, field_h),
                   "•" * 8)

    # Clock (bottom-right)
    font_clock = get_font(size=12)
    time_before = f"5:07:{seconds_before:02d} PM"
    draw.text((x + box_w - 80, y + box_h - 25), time_before,
              fill=THEME_WINDOWS["text"], font=font_clock)

    save(img, output_before)

    # AFTER: seconds changed
    img2, draw2 = canvas(bg_color="#0078d7")
    draw2.rectangle([x + 4, y + 4, x + box_w + 3, y + box_h + 3], fill="#00000040")
    draw2.rectangle([x, y, x + box_w - 1, y + box_h - 1],
                   fill="#ffffff", outline=THEME_WINDOWS["border"])
    draw2.text((x + box_w//2 - 30, y + 20), "Welcome",
               fill=THEME_WINDOWS["text"], font=font_title)
    draw_textfield(draw2, (x + box_w//2 - field_w//2, y + 60, field_w, field_h),
                   "Administrator")
    draw_textfield(draw2, (x + box_w//2 - field_w//2, y + 60 + field_h + 16, field_w, field_h),
                   "•" * 8)
    time_after = f"5:07:{seconds_after:02d} PM"
    draw2.text((x + box_w - 80, y + box_h - 25), time_after,
               fill=THEME_WINDOWS["text"], font=font_clock)

    save(img2, output_after)


# --- NOTIFICATION TOAST (meaningful) --------------------------------------

def pair_toast_appear(output_before, output_after, message="Updates available"):
    """Settings panel with toast appearing. Meaningful delta."""
    # BEFORE: no toast
    img, draw = canvas()
    window_rect = (300, 150, 800, 500)

    def content_no_toast(d, rect):
        from settings_scene import draw_settings_content
        draw_settings_content(d, rect, notification=None, style="windows")

    draw_window(draw, window_rect, "Settings", THEME_WINDOWS, content_func=content_no_toast)
    save(img, output_before)

    # AFTER: toast appears
    img2, draw2 = canvas()

    def content_with_toast(d, rect):
        from settings_scene import draw_settings_content
        draw_settings_content(d, rect, notification=message, style="windows")

    draw_window(draw2, window_rect, "Settings", THEME_WINDOWS, content_func=content_with_toast)
    save(img2, output_after)


# --- NEW COMMAND-LINE TEXT (meaningful) ------------------------------------

def pair_terminal_text(output_before, output_after, before_text="echo hello",
                       after_text="echo hello\nhello"):
    """Terminal with new text appended. Meaningful delta."""
    img, draw = canvas()
    window_rect = (400, 200, 600, 400)

    # BEFORE: only prompt
    def content_before(d, rect):
        x, y, w, h = rect
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=THEME_TERMINAL["bg"])
        font = get_font(size=14, mono=True)
        d.text((x + 10, y + 10), f"{THEME_TERMINAL['prompt']}user@host:~$",
               fill=THEME_TERMINAL['prompt'], font=font)
        # Caret
        caret_x = x + 10 + len("user@host:~$ ") * 8
        d.rectangle([caret_x, y + 28, caret_x + 1, y + 44],
                   fill=THEME_TERMINAL["text"])

    draw_window(draw, window_rect, "Terminal", THEME_WINDOWS, content_func=content_before)
    save(img, output_before)

    # AFTER: command + output
    img2, draw2 = canvas()
    lines = after_text.split("\n")

    def content_after(d, rect):
        x, y, w, h = rect
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=THEME_TERMINAL["bg"])
        font = get_font(size=14, mono=True)
        d.text((x + 10, y + 10), f"{THEME_TERMINAL['prompt']}user@host:~$",
               fill=THEME_TERMINAL['prompt'], font=font)
        for i, line in enumerate(lines):
            d.text((x + 10, y + 28 + i * 18), line,
                   fill=THEME_TERMINAL['text'], font=font)
        # Caret after last line
        caret_y = y + 28 + len(lines) * 18
        caret_x = x + 10 + len(lines[-1]) * 8
        d.rectangle([caret_x, caret_y, caret_x + 1, caret_y + 16],
                   fill=THEME_TERMINAL["text"])

    draw_window(draw2, window_rect, "Terminal", THEME_WINDOWS, content_func=content_after)
    save(img2, output_after)


# --- DASHBOARD METRIC UPDATE (meaningful) ----------------------------------

def pair_dashboard_metric(output_before, output_after, cpu_before=28, cpu_after=65):
    """Task manager with CPU metric changing. Meaningful delta."""
    # BEFORE
    img, draw = canvas()
    window_rect = (200, 100, 900, 600)

    def content_before(d, rect):
        from task_manager_scene import draw_task_manager_content
        draw_task_manager_content(d, rect, stats={"cpu": cpu_before, "memory": 52,
                                                   "disk": 12, "network": (125, 450)})

    draw_window(draw, window_rect, "Task Manager", THEME_WINDOWS, content_func=content_before)
    save(img, output_before)

    # AFTER
    img2, draw2 = canvas()

    def content_after(d, rect):
        from task_manager_scene import draw_task_manager_content
        draw_task_manager_content(d, rect, stats={"cpu": cpu_after, "memory": 52,
                                                  "disk": 12, "network": (125, 450)})

    draw_window(draw2, window_rect, "Task Manager", THEME_WINDOWS, content_func=content_after)
    save(img2, output_after)


if __name__ == "__main__":
    # Generate all pair types
    print("Generating change-detection pairs...")

    # Caret blink (trivial)
    pair_caret_blink("images/synth/pair_caret_blink_before.png",
                     "images/synth/pair_caret_blink_after.png")

    # Clock seconds ticking (trivial)
    pair_clock_tick("images/synth/pair_clock_tick_before.png",
                    "images/synth/pair_clock_tick_after.png",
                    seconds_before=15, seconds_after=16)

    # Toast appear (meaningful)
    pair_toast_appear("images/synth/pair_toast_before.png",
                      "images/synth/pair_toast_after.png")

    # New terminal text (meaningful)
    pair_terminal_text("images/synth/pair_term_text_before.png",
                       "images/synth/pair_term_text_after.png",
                       before_text="echo hello",
                       after_text="echo hello\nhello")

    # Dashboard metric update (meaningful)
    pair_dashboard_metric("images/synth/pair_dashboard_before.png",
                          "images/synth/pair_dashboard_after.png",
                          cpu_before=28, cpu_after=65)

    # Additional variants for coverage
    pair_caret_blink("images/synth/pair_caret_blink2_before.png",
                     "images/synth/pair_caret_blink2_after.png",
                     text="ls -la")

    pair_clock_tick("images/synth/pair_clock_tick2_before.png",
                    "images/synth/pair_clock_tick2_after.png",
                    seconds_before=42, seconds_after=43)

    pair_terminal_text("images/synth/pair_term_text2_before.png",
                       "images/synth/pair_term_text2_after.png",
                       before_text="git status",
                       after_text="git status\nOn branch main\nnothing to commit")

    pair_dashboard_metric("images/synth/pair_dashboard2_before.png",
                          "images/synth/pair_dashboard2_after.png",
                          cpu_before=15, cpu_after=89)

    print("\n✅ Generated 8 before/after pairs (4 delta types × 2 variants each)")
