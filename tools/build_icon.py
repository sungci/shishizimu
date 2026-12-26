"""Generate the app mark, browser favicon and multi-size Windows icon (Pillow)."""
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MINT, INK = "#71e6ce", "#092923"
BARS = ((18, 26, 33), (25, 21, 38), (32, 17, 42), (39, 23, 36), (46, 26, 33))
SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def vector():
    strokes = "".join(f"M{x} {y}V{end}" for x, y, end in BARS)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        f'<rect width="64" height="64" rx="15" fill="{MINT}"/>'
        f'<path fill="{INK}" d="M19 12H45A10 10 0 0 1 55 22V37A10 10 0 0 1 45 47H29L17 55V47'
        'A10 10 0 0 1 9 37V22A10 10 0 0 1 19 12Z"/>'
        f'<path d="{strokes}" stroke="{MINT}" stroke-width="4" stroke-linecap="round"/></svg>'
    )


def raster():
    scale = 16
    icon = Image.new("RGBA", (64 * scale, 64 * scale))
    draw = ImageDraw.Draw(icon)

    def box(x, y, right, bottom, radius, fill):
        bounds = (x * scale, y * scale, right * scale - 1, bottom * scale - 1)
        draw.rounded_rectangle(bounds, radius=radius * scale, fill=fill)

    box(0, 0, 64, 64, 15, MINT)
    box(9, 12, 55, 47, 10, INK)
    draw.polygon([(x * scale, y * scale) for x, y in ((17, 44), (17, 55), (32, 45))], fill=INK)
    for x, y, end in BARS:
        box(x - 2, y - 2, x + 2, end + 2, 2, MINT)
    return icon


def main():
    assets = ROOT / "assets"
    svg = vector()
    (assets / "app_icon.svg").write_text(svg + "\n", encoding="utf8", newline="\n")
    image = raster()
    data = BytesIO()
    image.resize((256, 256), Image.Resampling.LANCZOS).save(
        data, format="ICO", sizes=[(s, s) for s in SIZES],
    )
    (assets / "app_icon.ico").write_bytes(data.getvalue())
    # The desktop server serves a single HTML document, with no assets route.
    page = ROOT / "subtitle.html"
    content = page.read_text(encoding="utf8")
    mark = '<link rel="icon" href="data:image/svg+xml,' + quote(svg, safe="") + '">'
    head, body = content.split("</head>", 1)
    previous = next((line for line in head.splitlines() if line.startswith('<link rel="icon"')), None)
    if previous:
        head = head.replace(previous, mark, 1)
    else:
        head = head.replace("<style>", mark + "\n<style>", 1)
    content = head + "</head>" + body
    if content != page.read_text(encoding="utf8"):
        page.write_text(content, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
