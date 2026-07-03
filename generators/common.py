#!/usr/bin/env python3
"""
Shared utilities for synthetic screenshot generation via Pillow.

Provides theme palettes, window chrome (title bar, borders), font loading, and
1920×1080 canvas helpers. Scene generators build on these primitives.
"""

from PIL import Image, ImageDraw, ImageFont
import os

# --- Theme palettes ---------------------------------------------------------

THEME_WINDOWS = {
    "bg": "#f0f0f0",
    "titlebar_bg": "#ffffff",
    "titlebar_text": "#000000",
    "window_bg": "#ffffff",
    "text": "#000000",
    "border": "#d0d0d0",
    "accent": "#0078d7",
    "button_hover": "#e5f1fb",
}

THEME_LINUX = {
    "bg": "#2e3440",
    "titlebar_bg": "#3b4252",
    "titlebar_text": "#eceff4",
    "window_bg": "#eceff4",
    "text": "#2e3440",
    "border": "#4c566a",
    "accent": "#5e81ac",
    "button_hover": "#81a1c1",
}

THEME_TERMINAL = {
    "bg": "#1e1e1e",
    "text": "#f0f0f0",
    "prompt": "#4ec9b0",
    "comment": "#6a9955",
    "keyword": "#569cd6",
    "string": "#ce9178",
}

# --- Fonts ------------------------------------------------------------------

def get_font(size, bold=False, mono=False):
    """Load a font with given size, bold, and mono options.

    Tries common TTF paths in /usr/share/fonts.
    """
    bold_suffix = "Bold" if bold else ""
    mono_names = ["DejaVuSansMono", "LiberationMono", "UbuntuMono", "NotoSansMono"]
    sans_names = ["DejaVuSans", "LiberationSans", "Ubuntu", "NotoSans"]
    names = mono_names if mono else sans_names

    for name in names:
        # Try standard truetype paths (Linux and macOS)
        for base in ["/usr/share/fonts/truetype", "/usr/share/fonts", "/System/Library/Fonts", "/Library/Fonts"]:
            if not os.path.exists(base):
                continue
            for f in os.listdir(base):
                if name.lower() in f.lower() and f.endswith(".ttf"):
                    if bold and "bold" not in f.lower():
                        continue
                    path = os.path.join(base, f)
                    try:
                        return ImageFont.truetype(path, size)
                    except Exception:
                        continue

    # Fallback to default
    return ImageFont.load_default()


# --- Canvas helpers ---------------------------------------------------------

def canvas(width=1920, height=1080, bg_color="#f0f0f0"):
    """Create a new 1920×1080 canvas with the given background color."""
    img = Image.new("RGB", (width, height), bg_color)
    return img, ImageDraw.Draw(img)


def save(img, path):
    """Save an image to the given path, creating directories if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)
    print(f"  → {path}")


# --- Window chrome ----------------------------------------------------------

def draw_titlebar(draw, rect, title, theme, close_button=True):
    """Draw a window title bar with title and optional close button.

    rect: (x, y, w, h) of the title bar area.
    """
    x, y, w, h = rect

    # Title bar background
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=theme["titlebar_bg"])

    # Title text
    font = get_font(size=14)
    text_y = y + (h - font.size) // 2
    draw.text((x + 10, text_y), title, fill=theme["titlebar_text"], font=font)

    # Close button (X) at top-right
    if close_button:
        btn_w, btn_h = 46, h - 4
        btn_x = x + w - btn_w - 2
        btn_y = y + 2
        draw.rectangle([btn_x, btn_y, btn_x + btn_w - 1, btn_y + btn_h - 1],
                      fill=theme["bg"], outline=theme["border"])
        # Draw X
        font = get_font(size=12)
        draw.text((btn_x + btn_w//2 - 4, btn_y + btn_h//2 - 8),
                  "×", fill=theme["text"], font=font)


def draw_window(draw, rect, title, theme, content_func=None,
                close_button=True):
    """Draw a complete window: title bar + content area.

    rect: (x, y, w, h) of the full window.
    content_func: optional function(draw, content_rect) to draw inside.
    """
    x, y, w, h = rect

    # Window shadow (simple offset)
    shadow_offset = 4
    draw.rectangle([x + shadow_offset, y + shadow_offset,
                   x + w + shadow_offset - 1, y + h + shadow_offset - 1],
                  fill="#00000080")

    # Title bar (top 32px)
    titlebar_h = 32
    draw_titlebar(draw, (x, y, w, titlebar_h), title, theme, close_button)

    # Content area
    content_rect = (x, y + titlebar_h, w, h - titlebar_h)
    draw.rectangle([content_rect[0], content_rect[1],
                   content_rect[0] + content_rect[2] - 1,
                   content_rect[1] + content_rect[3] - 1],
                  fill=theme["window_bg"], outline=theme["border"])

    if content_func:
        # Provide content rect as (x, y, w, h)
        content_func(draw, (content_rect[0], content_rect[1],
                           content_rect[2], content_rect[3]))


# --- Utility shapes ---------------------------------------------------------

def draw_button(draw, rect, text, theme=THEME_WINDOWS, active=False):
    """Draw a clickable button."""
    x, y, w, h = rect
    fill = theme["button_hover"] if active else theme["bg"]
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=fill, outline=theme["border"])
    font = get_font(size=13)
    draw.text((x + w//2 - 4, y + (h - font.size)//2),
              text, fill=theme["text"], font=font)


def draw_textfield(draw, rect, text, theme=THEME_WINDOWS, focused=False):
    """Draw a text input field."""
    x, y, w, h = rect
    draw.rectangle([x, y, x + w - 1, y + h - 1],
                  fill=theme["bg"], outline=theme["accent"] if focused else theme["border"])
    font = get_font(size=13, mono=False)
    draw.text((x + 4, y + (h - font.size)//2),
              text, fill=theme["text"], font=font)
