#!/usr/bin/env python3
"""
Login screen scene generator for Part 1 test cases.

Generates a synthetic OS login screen with:
- a centered login box
- username field
- password field (with dots)
- a submit button
- optional branding/background
"""

from PIL import Image, ImageDraw
from common import (
    canvas, save, draw_textfield, draw_button,
    get_font, THEME_WINDOWS
)


def draw_login_box(draw, center_x, center_y, username="Administrator",
                   password_dots=8, button_text="Sign in"):
    """Draw a centered login box."""
    box_w, box_h = 360, 220
    x = center_x - box_w // 2
    y = center_y - box_h // 2

    # Shadow
    draw.rectangle([x + 4, y + 4, x + box_w + 3, y + box_h + 3],
                  fill="#00000040")

    # Box background
    draw.rectangle([x, y, x + box_w - 1, y + box_h - 1],
                  fill="#ffffff", outline=THEME_WINDOWS["border"])

    # Branding / title
    font_title = get_font(size=18, bold=True)
    title = "Welcome"
    draw.text((x + box_w//2 - 30, y + 20),
              title, fill=THEME_WINDOWS["text"], font=font_title)

    # Username field
    field_w, field_h = 200, 32
    user_field_y = y + 60
    draw_textfield(draw, (x + box_w//2 - field_w//2, user_field_y, field_w, field_h),
                   username, focused=True)

    # Password field
    pass_field_y = user_field_y + field_h + 16
    draw_textfield(draw, (x + box_w//2 - field_w//2, pass_field_y, field_w, field_h),
                   "•" * password_dots, focused=False)

    # Sign in button
    btn_w, btn_h = 80, 32
    btn_y = pass_field_y + field_h + 20
    draw_button(draw, (x + box_w//2 - btn_w//2, btn_y, btn_w, btn_h),
                button_text, active=True)


def generate_login(output_path, username="Administrator",
                   background_color="#0078d7"):
    """Generate a login screen.

    output_path: where to save the PNG.
    username: pre-filled username.
    background_color: brand color for the background.
    """
    img, draw = canvas(bg_color=background_color)

    # Centered login box
    draw_login_box(draw, 1920//2, 1080//2, username=username)

    save(img, output_path)


if __name__ == "__main__":
    # Generate sample login screens
    generate_login("images/synth/login_01.png", username="Administrator")
    generate_login("images/synth/login_02.png", username="devuser")
    generate_login("images/synth/login_03.png", username="root")

    print("\n✅ Generated 3 login samples")
