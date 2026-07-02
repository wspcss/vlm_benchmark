#!/usr/bin/env python3
"""
Settings panel scene generator for Part 1 and Part 2 test cases.

Generates a synthetic settings/control panel window with:
- a list of setting categories on the left
- a detail pane on the right
- toggle switches or dropdowns for settings
- optional notification toast overlay
"""

from PIL import Image, ImageDraw
from common import (
    canvas, save, draw_window,
    get_font, THEME_WINDOWS, THEME_LINUX
)


def draw_toggle(draw, x, y, on=False, theme=THEME_WINDOWS):
    """Draw a toggle switch (checkbox-like)."""
    w, h = 40, 20
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=theme["bg"], outline=theme["border"])
    # Circle indicator
    cx = x + (w - 10) if on else x + 10
    cy = y + h // 2
    draw.ellipse([cx - 5, cy - 5, cx + 4, cy + 4],
                fill=theme["accent"] if on else theme["text"])


def draw_settings_content(draw, rect, categories=None, settings=None,
                          notification=None, style="windows"):
    """Draw settings panel content: category sidebar + detail pane."""
    x, y, w, h = rect
    padding = 10

    theme = THEME_WINDOWS if style == "windows" else THEME_LINUX

    # Clear
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=theme["window_bg"])

    font = get_font(size=13)

    # Sidebar (categories)
    sidebar_w = 200
    draw.rectangle([x + padding, y + padding,
                   x + padding + sidebar_w - 1, y + h - padding - 1],
                  fill="#f8f9fa" if style == "windows" else theme["bg"],
                  outline=theme["border"])

    if categories is None:
        categories = ["System", "Display", "Sound", "Network", "Privacy"]

    cat_y = y + padding + 10
    for i, cat in enumerate(categories):
        cat_y_item = cat_y + i * 32
        if cat_y_item + 28 > y + h - padding:
            break
        # Highlight first item
        if i == 0:
            draw.rectangle([x + padding, cat_y_item,
                           x + padding + sidebar_w - 1, cat_y_item + 27],
                          fill=theme["accent"], outline=None)
            text_color = "#ffffff"
        else:
            text_color = theme["text"]
        draw.text((x + padding + 10, cat_y_item + 6), cat,
                  fill=text_color, font=font)

    # Detail pane
    detail_x = x + padding + sidebar_w + padding
    detail_w = w - sidebar_w - 3 * padding

    # Section title
    draw.text((detail_x, y + padding + 10), categories[0] if categories else "System",
              fill=theme["text"], font=get_font(size=16, bold=True))

    # Settings rows
    if settings is None:
        settings = [
            ("Dark mode", True),
            ("Notifications", True),
            ("Auto-update", False),
            ("Location services", False),
        ]

    row_y = y + padding + 50
    for i, (label, is_on) in enumerate(settings):
        row_y_item = row_y + i * 40
        if row_y_item + 32 > y + h - padding:
            break

        draw.text((detail_x, row_y_item + 6), label,
                  fill=theme["text"], font=font)
        draw_toggle(draw, detail_x + detail_w - 60, row_y_item + 6,
                   on=is_on, theme=theme)

    # Notification toast overlay (if provided)
    if notification:
        toast_w, toast_h = 320, 80
        toast_x = detail_x + detail_w//2 - toast_w//2
        toast_y = y + h - padding - toast_h - 10

        # Shadow
        draw.rectangle([toast_x + 3, toast_y + 3,
                       toast_x + toast_w + 2, toast_y + toast_h + 2],
                      fill="#00000040")
        # Toast box
        draw.rectangle([toast_x, toast_y, toast_x + toast_w - 1, toast_y + toast_h - 1],
                      fill="#ffffff", outline=theme["border"])
        # Icon + text
        draw.text((toast_x + 15, toast_y + 15), "🔔",
                  fill=theme["text"], font=get_font(size=20))
        draw.text((toast_x + 50, toast_y + 20), notification,
                  fill=theme["text"], font=font)
        draw.text((toast_x + 50, toast_y + 45), "Dismiss",
                  fill=theme["accent"], font=get_font(size=11))


def generate_settings(output_path, title="Settings", categories=None,
                      settings=None, notification=None, style="windows",
                      window_rect=(300, 150, 800, 500)):
    """Generate a settings panel window.

    output_path: where to save.
    title: window title.
    categories: list of category names for sidebar.
    settings: list of (label, bool_on) pairs.
    notification: text for a toast notification overlay (None = no toast).
    style: "windows" or "linux".
    window_rect: (x, y, w, h).
    """
    img, draw = canvas()

    def content(d, rect):
        draw_settings_content(d, rect, categories, settings, notification, style)

    theme = THEME_WINDOWS if style == "windows" else THEME_LINUX
    draw_window(draw, window_rect, title, theme, content_func=content)

    save(img, output_path)


if __name__ == "__main__":
    # Windows settings panel
    generate_settings("images/synth/settings_win_01.png",
                      title="Settings",
                      categories=["System", "Display", "Sound", "Network"],
                      settings=[("Dark mode", True), ("Notifications", True),
                                ("Auto-update", False)],
                      style="windows")

    # Settings with notification toast
    generate_settings("images/synth/settings_win_toast_01.png",
                      title="Settings",
                      categories=["System", "Display"],
                      settings=[("Dark mode", True)],
                      notification="New updates available",
                      style="windows")

    # Linux settings
    generate_settings("images/synth/settings_linux_01.png",
                      title="Settings",
                      categories=["System", "Display", "Privacy"],
                      settings=[("Dark mode", False), ("Location services", True)],
                      style="linux")

    print("\n✅ Generated 3 settings panel samples")
