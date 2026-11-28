"""Graphical abstract of SAFE as a draw.io file (native shapes, editable).

    python make_ga_drawio.py   -> ../diagrams/graphical_abstract.drawio
Export for the paper (draw.io desktop):
    draw.io.exe -x -f pdf --crop -o ../paper/graphical_abstract_drawio.pdf ../diagrams/graphical_abstract.drawio
The numbers in panel 5 are read from ../paper/numbers.tex, so they match the paper.
"""
import os
import re
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "Helvetica"
TEAL, BLUE, RED, ORANGE, NAVY = "#007267", "#1F3FA8", "#B8322B", "#D9772B", "#004393"
INK, MUTED = "#1D2430", "#5B6472"


def numbers():
    txt = open(os.path.join(HERE, "..", "paper", "numbers.tex"), encoding="utf-8").read()
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", txt)}


class D:
    def __init__(self):
        self.cells, self.n = [], 2

    def _id(self):
        self.n += 1
        return f"g{self.n}"

    def v(self, x, y, w, h, style, label=""):
        i = self._id()
        self.cells.append(
            f'<mxCell id="{i}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def text(self, x, y, w, h, html, size=13, color=INK, align="center", bold=False, extra=""):
        st = (f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={size};fontColor={color};"
              f"align={align};verticalAlign=middle;spacing=0;{'fontStyle=1;' if bold else ''}{extra}")
        return self.v(x, y, w, h, st, html)

    def rect(self, x, y, w, h, fill="#FFFFFF", stroke="none", sw=1, r=0, dash=False, extra=""):
        st = (f"rounded={1 if r else 0};arcSize={r};html=1;fillColor={fill};strokeColor={stroke};"
              f"strokeWidth={sw};{'dashed=1;' if dash else ''}{extra}")
        return self.v(x, y, w, h, st)

    def ellipse(self, cx, cy, r, fill, stroke="none", sw=1, dash=False):
        st = (f"ellipse;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
              f"{'dashed=1;' if dash else ''}")
        return self.v(cx - r, cy - r, 2 * r, 2 * r, st)

    def line(self, pts, color=INK, sw=1.5, dash=None, arrow=False, curved=False, label=""):
        i = self._id()
        st = (f"html=1;endArrow={'block' if arrow else 'none'};endFill=1;endSize=7;startArrow=none;"
              f"strokeColor={color};strokeWidth={sw};rounded=0;{'curved=1;' if curved else ''}"
              f"{'dashed=1;dashPattern=' + dash + ';' if dash else ''}")
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        mid = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
        mid = f'<Array as="points">{mid}</Array>' if mid else ""
        self.cells.append(
            f'<mxCell id="{i}" value="{escape(label)}" style="{st}" edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry"><mxPoint x="{x0}" y="{y0}" as="sourcePoint"/>'
            f'<mxPoint x="{x1}" y="{y1}" as="targetPoint"/>{mid}</mxGeometry></mxCell>')
        return i

    def pin(self, cx, cy, color, s=1.0):
        self.ellipse(cx, cy, 7 * s, color)
        self.v(cx - 5 * s, cy + 3 * s, 10 * s, 9 * s,
               f"triangle;direction=south;html=1;fillColor={color};strokeColor=none;")
        self.ellipse(cx, cy, 2.6 * s, "#FFFFFF")

    def star(self, cx, cy, size=20, color="#C8322B"):
        self.text(cx - size, cy - size, 2 * size, 2 * size, "&#9733;", size=size, color=color)

    def panel(self, x, y, w, h, num, title, color):
        self.rect(x, y, w, h, fill="#FFFFFF", stroke="none", r=6)          # no border, no shadow
        # heading without a background: number in a filled circle, title in the panel colour
        self.ellipse(x + 20, y + 17, 11, color)
        self.text(x + 9, y + 6, 22, 22, str(num), size=14, color="#FFFFFF", bold=True)
        self.text(x + 38, y + 4, w - 44, 26, title, size=17, color=color, align="left", bold=True)

    def save(self, path):
        body = "".join(self.cells)
        xml = ('<mxfile host="drawio" type="device"><diagram name="Graphical abstract" id="ga">'
               '<mxGraphModel dx="1400" dy="600" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
               'arrows="1" fold="1" page="0" pageScale="1" math="0" shadow="0">'
               f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram></mxfile>\n')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w", encoding="utf-8").write(xml)
        print("wrote", path)


def build(path):
    N = numbers()
    d = D()

    # ------------------------------------------------------------ 1. sparse sensing
    d.panel(0, 0, 260, 450, 1, "Sparse sensing", TEAL)
    d.rect(14, 46, 232, 300, fill="#EEF4F3", stroke="#D3E3E0", r=4)
    for gx in (60, 106, 152, 198):
        d.line([(gx, 46), (gx, 346)], color="#DCE9E6", sw=1)
    for gy in (96, 146, 196, 246, 296):
        d.line([(14, gy), (246, gy)], color="#DCE9E6", sw=1)
    d.line([(14, 228), (60, 205), (110, 245), (160, 215), (246, 236)], color="#C9D8F2", sw=11, curved=True)
    for x, y in [(48, 80), (120, 96), (200, 74), (70, 160), (176, 285), (60, 300), (212, 196)]:
        d.pin(x, y, TEAL)
    for x, y in [(160, 70), (30, 190), (226, 300), (110, 300), (150, 150), (40, 252)]:
        d.pin(x, y, "#B8C0CC")
    d.ellipse(128, 196, 34, "none", "#C8322B", 1.2)
    d.ellipse(128, 196, 22, "none", "#C8322B", 1.4)
    d.pin(128, 196, "#C8322B", 1.25)
    d.ellipse(146, 178, 9, "#C8322B")
    d.text(137, 169, 18, 18, "?", size=13, color="#FFFFFF", bold=True)
    d.text(14, 370, 232, 40, "40–90% of readings missing", size=16, bold=True)

    # ------------------------------------------------------------ 2. temporal path + residual
    d.panel(290, 0, 340, 210, 2, "Same station + nearby residual", BLUE)
    d.rect(355, 52, 90, 120, fill="#E7EBF8")
    d.line([(305, 175), (305, 50)], color="#7A8494", sw=1.2, arrow=True)
    d.line([(305, 175), (525, 175)], color="#7A8494", sw=1.2, arrow=True)
    d.line([(312, 140), (335, 128), (355, 120), (385, 92), (400, 84), (420, 98), (445, 112), (475, 104), (515, 110)],
           color="#B8BEC8", sw=2, curved=True)
    d.line([(355, 120), (445, 112)], color=BLUE, sw=2.4, dash="6 4")
    d.rect(350, 115, 10, 10, fill=BLUE)
    d.rect(440, 107, 10, 10, fill=BLUE)
    d.ellipse(400, 116, 5, BLUE)
    d.line([(400, 112), (400, 94)], color=TEAL, sw=2.4, arrow=True)
    d.star(400, 82, 17)
    d.text(406, 118, 30, 18, "<i>v</i><sub>T</sub>", size=14, color=BLUE)
    d.text(368, 92, 28, 18, "<i>γr</i>", size=14, color=TEAL)
    d.line([(355, 182), (355, 188), (445, 188), (445, 182)], color=BLUE, sw=1.2)
    d.text(370, 189, 60, 16, "gap <i>g</i>", size=12, color=BLUE)
    d.text(540, 74, 86, 20, "neighbour <i>r</i>", size=13, color=TEAL)
    d.line([(545, 150), (617, 150)], color=TEAL, sw=1.5, dash="5 3")
    d.line([(545, 150), (565, 148), (581, 108), (597, 148), (617, 150)], color="#8FBFB8", sw=2, curved=True)
    d.line([(581, 148), (581, 116)], color=TEAL, sw=2.4, arrow=True)
    d.line([(540, 175), (622, 175)], color="#7A8494", sw=1.2, arrow=True)

    # ------------------------------------------------------------ 3. spatial path
    d.panel(290, 240, 340, 210, 3, "Spatial path: rescaled KNN-ST", RED)
    cx, cy = 378, 352
    for r in (28, 50, 72):
        d.ellipse(cx, cy, r, "none", "#E8B4AE", 1.2, dash=True)
    for x, y in [(330, 300), (430, 300), (318, 380), (440, 400), (380, 420), (360, 290)]:
        d.ellipse(x, y, 3.5, "#B8C0CC")
    for x, y in [(402, 338), (352, 334), (350, 372), (408, 378)]:
        d.line([(cx, cy), (x, y)], color=RED, sw=1.8)
        d.ellipse(x, y, 6, RED)
    d.star(cx, cy, 17)
    d.text(464, 336, 160, 34, "4 nearest readings<br>⇒ <i>v</i><sub>S</sub>", size=14, align="left")

    # ------------------------------------------------------------ 4. validated blend
    d.panel(660, 0, 270, 450, 4, "Validated blend", ORANGE)
    d.text(672, 52, 246, 30, "learned from <b>known readings only</b>", size=14, color=INK)
    bx, by = 795, 200
    d.line([(630, 105), (700, 105), (745, 150), (757, 172)], color=BLUE, sw=3.5, arrow=True, curved=True)
    d.line([(630, 262), (700, 262), (740, 245), (757, 230)], color=RED, sw=3.5, arrow=True, curved=True)
    d.ellipse(bx, by, 44, "#FFF4E8", ORANGE, 2.6)
    d.text(bx - 40, by - 20, 80, 40, "<i>β</i><sub><i>b</i></sub>", size=28, color=INK)
    d.line([(690, 382), (690, 300)], color="#7A8494", sw=1.2, arrow=True)
    d.line([(690, 382), (900, 382)], color="#7A8494", sw=1.2, arrow=True)
    d.text(664, 292, 24, 20, "<i>β</i><sub><i>b</i></sub>", size=12, color=MUTED)
    d.text(830, 383, 72, 16, "gap length", size=11, color=MUTED)
    xs = [700, 730, 760, 790, 820, 850, 880]
    lo = [0.92, 0.94, 0.93, 0.86, 0.91, 0.92, 0.91]
    hi = [0.54, 0.64, 0.66, 0.51, 0.28, 0.30, 0.36]
    d.line([(x, 382 - 75 * v) for x, v in zip(xs, lo)], color=BLUE, sw=2)
    d.line([(x, 382 - 75 * v) for x, v in zip(xs, hi)], color=ORANGE, sw=2)
    d.text(884, 300, 40, 16, "40%", size=12, color=BLUE)
    d.text(884, 350, 40, 16, "90%", size=12, color=ORANGE)
    d.rect(672, 404, 246, 34, fill="#FDF1E6", stroke="none", r=10)
    d.text(672, 404, 246, 34, "<i>v̂</i> = <i>β</i><sub><i>b</i></sub>(<i>v</i><sub>T</sub> + <i>γ r</i>) + (1 − <i>β</i><sub><i>b</i></sub>) <i>v</i><sub>S</sub>",
           size=14)

    # ------------------------------------------------------------ 5. results
    d.panel(960, 0, 360, 450, 5, f"Results: {N['NUMdatasets']} datasets", TEAL)
    d.line([(840, 200), (958, 200)], color=NAVY, sw=3.5, arrow=True)
    d.text(975, 52, 330, 24, "error reduction vs. best baseline", size=13, color=MUTED)
    base, scale = 280, 11.0
    for gv in (5, 10, 15):
        y = base - gv * scale
        d.line([(1010, y), (1300, y)], color="#E1E5EA", sw=1)
        d.text(985, y - 8, 22, 16, str(gv), size=11, color=MUTED, align="right")
    d.line([(1010, base), (1300, base)], color="#7A8494", sw=1.2)
    d.text(984, 88, 26, 16, "(%)", size=12, color=MUTED)
    for i, (lab, key) in enumerate([("40%", "NUMredA"), ("60%", "NUMredB"), ("80%", "NUMredC"), ("90%", "NUMredD")]):
        v = float(N[key])
        x = 1025 + i * 70
        d.rect(x, base - v * scale, 44, v * scale, fill="#C8322B", stroke="none")
        d.text(x - 6, base - v * scale - 20, 56, 18, f"{v:.1f}", size=13)
        d.text(x - 6, base + 4, 56, 18, lab, size=12, color=MUTED)
    badges = [
        (975, 316, f"{N['NUMbeatbest']}/{N['NUMconfigs']}", "configurations better", "#C8322B", "#FBE9E7"),
        (1150, 316, f"−{N['NUMmeanred']}%", "mean error", "#C8322B", "#FBE9E7"),
        (1062, 384, N["NUMtimeyear"].replace("--", "–") + "×", "run time of KNN-ST", NAVY, "#E8EEF7"),
    ]
    for x, y, big, small, col, fill in badges:
        d.rect(x, y, 160, 58, fill=fill, stroke=col, sw=1.4, r=14)
        d.text(x, y + 4, 160, 30, big, size=21, bold=True)
        d.text(x, y + 33, 160, 20, small, size=12, color=INK)

    # ------------------------------------------------------------ arrows from panel 1
    d.line([(262, 120), (288, 100)], color=TEAL, sw=3, arrow=True)
    d.line([(262, 330), (288, 350)], color=TEAL, sw=3, arrow=True)
    d.save(path)


if __name__ == "__main__":
    build(os.path.join(HERE, "..", "diagrams", "graphical_abstract.drawio"))
