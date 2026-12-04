import argparse
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def plain(text):
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"\*([^*]+)\*", r"\1", text).strip()


class Report:
    def __init__(self, destination):
        self.pdf = PdfPages(destination)
        self.page_number = 0
        self.figure = None
        self.left, self.right = 46, 566
        self.top, self.bottom = 746, 48
        self.new_page()

    def new_page(self):
        if self.figure is not None:
            self.save_page()
        self.page_number += 1
        self.figure = plt.figure(figsize=(8.5, 11), dpi=72, facecolor="white")
        self.y = self.top

    def save_page(self):
        self.figure.text(.5, 25 / 792, str(self.page_number), ha="center",
                         va="center", fontsize=9, color="#666666")
        self.pdf.savefig(self.figure)
        plt.close(self.figure)

    def close(self):
        self.save_page()
        self.pdf.close()

    def width(self, text, size=10, bold=False, mono=False):
        font = FontProperties(family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                              size=size, weight="bold" if bold else "normal")
        return self.figure.canvas.get_renderer().get_text_width_height_descent(
            text, font, ismath=False
        )[0]

    def wrap(self, text, width, size=10, bold=False, mono=False):
        lines, current = [], ""
        for word in text.split():
            candidate = f"{current} {word}".strip()
            if self.width(candidate, size, bold, mono) <= width:
                current = candidate
                continue
            if current:
                lines.append(current)
            current = ""
            for character in word:
                if current and self.width(current + character, size, bold, mono) > width:
                    lines.append(current)
                    current = ""
                current += character
        if current:
            lines.append(current)
        return lines or [""]

    def text(self, x, y, value, size=10, bold=False, mono=False, color="#222222", url=None):
        self.figure.text(x / 612, y / 792, value, va="top", fontsize=size,
                         family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                         weight="bold" if bold else "normal", color=color,
                         parse_math=False, url=url)

    def paragraph(self, value, size=10, bold=False, mono=False, indent=0, keep_next=False, url=None):
        lines = self.wrap(value, self.right - self.left - indent, size, bold, mono)
        line_height = size * 1.45
        height = len(lines) * line_height + 7
        reserve = 30 if keep_next else 0
        if self.y - height - reserve < self.bottom and height < self.top - self.bottom:
            self.new_page()
        for line in lines:
            if self.y - line_height < self.bottom:
                self.new_page()
            color = "#174b76" if url else "#222222"
            self.text(self.left + indent, self.y, line, size, bold, mono, color=color, url=url)
            self.y -= line_height
        self.y -= 7

    def image(self, path, caption):
        pixels = plt.imread(path)
        width = self.right - self.left
        height = width * pixels.shape[0] / pixels.shape[1]
        if height > 480:
            width *= 480 / height
            height = 480
        caption_lines = self.wrap(caption, self.right - self.left, 9) if caption else []
        needed = height + 14 + len(caption_lines) * 12
        if self.y - needed < self.bottom:
            self.new_page()
        x = (612 - width) / 2
        axes = self.figure.add_axes([x / 612, (self.y - height) / 792,
                                    width / 612, height / 792])
        # Embed the source pixels in the PDF without resampling to the page DPI.
        axes.imshow(pixels, interpolation="none")
        axes.axis("off")
        self.y -= height + 5
        for line in caption_lines:
            self.text(self.left, self.y, line, size=9, color="#555555")
            self.y -= 12
        self.y -= 12

    def table(self, rows):
        columns = max(map(len, rows))
        rows = [row + [""] * (columns - len(row)) for row in rows]
        desired = [min(240, max(70, max(self.width(row[i], 9) for row in rows)))
                   for i in range(columns)]
        widths = [weight / sum(desired) * (self.right - self.left) for weight in desired]

        def row_lines(row, header=False):
            return [self.wrap(cell, width - 14, 9, bold=header)
                    for cell, width in zip(row, widths)]

        def draw_row(row, header=False):
            cells = row_lines(row, header)
            height = max(map(len, cells)) * 12.5 + 12
            if header:
                self.figure.add_artist(Rectangle(
                    (self.left / 612, (self.y - height) / 792),
                    (self.right - self.left) / 612, height / 792,
                    transform=self.figure.transFigure, facecolor="#edf1f3", edgecolor="none"
                ))
            x = self.left
            for cell, width in zip(cells, widths):
                for index, line in enumerate(cell):
                    self.text(x + 7, self.y - 5 - index * 12.5, line, 9, header)
                x += width
            self.y -= height
            self.figure.add_artist(plt.Line2D(
                [self.left / 612, self.right / 612], [self.y / 792, self.y / 792],
                transform=self.figure.transFigure, color="#d6dce0", linewidth=.5
            ))

        header_height = max(map(len, row_lines(rows[0], True))) * 12.5 + 12
        first_height = max(map(len, row_lines(rows[1]))) * 12.5 + 12 if len(rows) > 1 else 0
        total_height = header_height + sum(
            max(map(len, row_lines(row))) * 12.5 + 12 for row in rows[1:]
        )
        if (total_height <= self.top - self.bottom and self.y - total_height < self.bottom
                or self.y - header_height - first_height < self.bottom):
            self.new_page()
        draw_row(rows[0], True)
        for row in rows[1:]:
            height = max(map(len, row_lines(row))) * 12.5 + 12
            if self.y - height < self.bottom:
                self.new_page()
                draw_row(rows[0], True)
            draw_row(row)
        self.y -= 13


def render(source, destination):
    lines = source.read_text().splitlines()
    report = Report(destination)
    position = 0
    try:
        while position < len(lines):
            line = lines[position].strip()
            position += 1
            if not line or line == "---":
                continue
            if line == "<!-- pagebreak -->":
                if report.y < report.top:
                    report.new_page()
            elif line.startswith("```"):
                while position < len(lines) and not lines[position].startswith("```"):
                    report.paragraph(lines[position], size=8.5, mono=True)
                    position += 1
                position += 1
            elif line.startswith("|"):
                table = [line]
                while position < len(lines) and lines[position].strip().startswith("|"):
                    table.append(lines[position].strip())
                    position += 1
                rows = [[plain(cell) for cell in row.strip("|").split("|")]
                        for row in table if not re.fullmatch(r"[|\s:\-]+", row)]
                report.table(rows)
            elif image := re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line):
                report.image(source.parent / image.group(2), plain(image.group(1)))
            elif heading := re.match(r"^(#{1,6})\s+(.+)$", line):
                level = len(heading.group(1))
                report.paragraph(plain(heading.group(2)), size=17 if level == 1 else 12,
                                 bold=True, keep_next=True)
            elif link := re.fullmatch(r"- \[([^\]]+)\]\((https?://[^)]+)\)", line):
                report.paragraph(f"- {plain(link.group(1))}", indent=7, url=link.group(2))
            elif line.startswith("- [x] "):
                report.paragraph(f"✓ {plain(line[6:])}", indent=7)
            elif re.match(r"^([-*]|\d+\.)\s+", line):
                report.paragraph(plain(line), indent=7)
            else:
                paragraph = [line.lstrip("> ")]
                while position < len(lines) and lines[position].strip():
                    following = lines[position].strip()
                    if following == "<!-- pagebreak -->" or re.match(
                        r"^(#|\||!\[|```|[-*]\s|\d+\.\s)", following
                    ):
                        break
                    paragraph.append(following.lstrip("> "))
                    position += 1
                report.paragraph(plain(" ".join(paragraph)))
    finally:
        report.close()
    print(f"Saved {destination} ({report.page_number} pages)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the project report with its figures")
    parser.add_argument("--source", type=Path, default=ROOT / "reports/Joint_Final_Report.md")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/Joint_Final_Report.pdf")
    args = parser.parse_args()
    render(args.source, args.output)
