"""Write the method flow diagrams as draw.io files (open and edit them at
https://app.diagrams.net or in draw.io desktop).

    python make_drawio.py            -> ../diagrams/safe_flow.drawio
                                        ../../paper_revised/figures/safe_flow.drawio
Export to PDF for LaTeX (draw.io desktop):
    draw.io.exe -x -f pdf --crop -o safe_flow.pdf safe_flow.drawio
"""
import os
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "Helvetica"
BLUE, TEAL = "#004393", "#007267"
SY = 1.35          # vertical scale of the layout (room for the 14-pt text, readable at column width)


class Diagram:
    def __init__(self, name):
        self.name, self.cells, self.n = name, [], 2

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def box(self, x, y, w, h, html, fill="#FFFFFF", stroke="#333333", bold_title=None,
            shape="rounded=1;arcSize=8", font=14):
        i = self._id()
        y, h = y * SY, h * SY
        style = (f"{shape};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                 f"fontFamily={FONT};fontSize={font};spacing=4;align=center;verticalAlign=middle;")
        label = (f"<b>{bold_title}</b><br>" if bold_title else "") + html
        self.cells.append(f'<mxCell id="{i}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" '
                          f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'as="geometry"/></mxCell>')
        return i

    def diamond(self, x, y, w, h, html, font=14):
        return self.box(x, y, w, h, html, shape="rhombus", font=font)

    def text(self, x, y, w, h, html, font=13, color="#333333", align="center"):
        i = self._id()
        style = (f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={font};fontColor={color};"
                 f"align={align};verticalAlign=middle;")
        self.cells.append(f'<mxCell id="{i}" value="{escape(html, {chr(34): "&quot;"})}" style="{style}" '
                          f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'as="geometry"/></mxCell>')
        return i

    def arrow(self, a, b, label="", exit=None, entry=None, dashed=False, points=()):
        i = self._id()
        style = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=6;"
                 f"strokeColor=#333333;fontFamily={FONT};fontSize=13;labelBackgroundColor=#FFFFFF;")
        if dashed:
            style += "dashed=1;"
        if exit:
            style += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
        if entry:
            style += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
        pts = "".join(f'<mxPoint x="{x}" y="{y * SY}"/>' for x, y in points)
        pts = f'<Array as="points">{pts}</Array>' if pts else ""
        self.cells.append(f'<mxCell id="{i}" value="{escape(label)}" style="{style}" edge="1" parent="1" '
                          f'source="{a}" target="{b}"><mxGeometry relative="1" as="geometry">{pts}'
                          f'</mxGeometry></mxCell>')
        return i

    def save(self, path):
        body = "".join(self.cells)
        xml = (f'<mxfile host="drawio" type="device"><diagram name="{self.name}" id="{self.name}">'
               f'<mxGraphModel dx="800" dy="600" grid="1" gridSize="10" guides="1" tooltips="1" '
               f'connect="1" arrows="1" fold="1" page="0" pageScale="1" math="0" shadow="0">'
               f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel>'
               f'</diagram></mxfile>\n')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w", encoding="utf-8").write(xml)
        print("wrote", path)


def i(s):
    return f"<i>{s}</i>"


def sub(a, b):
    return f"<i>{a}</i><sub>{b}</sub>"


# ------------------------------------------------------------------ SAFE (old paper)
def safe_flow(path):
    d = Diagram("SAFE flow")
    W = 520
    inp = d.box(0, 0, W, 34, f"Known readings 𝒦 and missing readings ℳ, each ({i('lat')}, {i('lon')}, {i('t')}, {i('v')}, {i('s')})",
                fill="#EEEEEE")
    pre = d.box(0, 56, W, 46, f"Scale {i('lat')}, {i('lon')}, {i('t')} to [0, 1]; sort each station's known readings by time;<br>"
                f"compute τ by Eq. (6) and δ by Eq. (8) (Algorithm 2)")
    tp = d.box(0, 128, 245, 92, f"(station {i('s')} only)<br>({sub('t','b')}, {sub('v','b')}) and ({sub('t','a')}, {sub('v','a')}) around {i('t')}<br>"
               f"{sub('v','T')} by Eq. (3)<br>{sub('c','T')} = 1/(1 + {i('g')}/τ), Eq. (4)",
               fill="#E8EEF9", stroke=BLUE, bold_title="Temporal path")
    sp = d.box(275, 128, 245, 92, f"(KNN-ST)<br>{i('k')} nearest known readings by {sub('d','ST')}<br>"
               f"{sub('v','S')} by Eq. (2)<br>{sub('c','S')} = 1/(1 + {i('D̄')}/δ), Eq. (7)",
               fill="#FBEAEA", stroke="#A33", bold_title="Spatial path")
    lam = d.box(150, 246, 220, 32, f"λ = {sub('c','T')} / ({sub('c','T')} + {sub('c','S')}), Eq. (9)")
    dec = d.diamond(190, 300, 140, 56, f"λ ≥ ρ ?")
    mix = d.box(0, 380, 245, 36, f"{i('v̂')} = λ {sub('v','T')} + (1 − λ) {sub('v','S')}")
    fb = d.box(275, 380, 245, 36, f"Fallback rule: {i('v̂')} = {sub('v','S')} (KNN-ST)")
    out = d.box(0, 440, W, 34, f"Estimate {i('v̂')} for every missing reading {i('x')} ∈ ℳ", fill="#EEEEEE")
    d.arrow(inp, pre)
    d.arrow(pre, tp, exit=(0.236, 1), entry=(0.5, 0))
    d.arrow(pre, sp, exit=(0.764, 1), entry=(0.5, 0))
    d.arrow(tp, lam, exit=(0.5, 1), entry=(0, 0.5), points=[(122.5, 262)])
    d.arrow(sp, lam, exit=(0.5, 1), entry=(1, 0.5), points=[(397.5, 262)])
    d.arrow(lam, dec)
    d.arrow(dec, mix, "yes", exit=(0, 0.5), entry=(0.5, 0), points=[(122.5, 328)])
    d.arrow(dec, fb, "no", exit=(1, 0.5), entry=(0.5, 0), points=[(397.5, 328)])
    d.arrow(mix, out, exit=(0.5, 1), entry=(0.236, 0))
    d.arrow(fb, out, exit=(0.5, 1), entry=(0.764, 0))
    d.save(path)


# ------------------------------------------------------------------ SAFE (new paper)
def safe_v2_flow(path):
    d = Diagram("SAFE flow")
    W = 540
    inp = d.box(0, 0, W, 40, "Hourly readings of fixed stations: known readings 𝒦 and missing cells ℳ<br>"
                f"(each cell = station {i('s')}, hour {i('t')}; loss rate unknown to the method)", fill="#EEEEEE")
    sc = d.box(0, 62, W, 34, f"<b>Step 1. Scales from 𝒦</b>: time scale τ (autocorrelation = 0.5), "
               f"space scale δ (median station distance)")
    val = d.box(0, 118, W, 58, "<b>Step 2. Leave-one-out validation on known readings only</b><br>"
                f"hold out each sampled known reading in turn &#8594; choose α (KNN-ST), "
                f"γ (residual weight), {sub('β','b')} (temporal share per gap bin {i('b')})",
                fill="#FFF6E0", stroke="#B8860B")
    tp = d.box(0, 204, 170, 86, f"same station {i('s')}<br>line through ({sub('t','b')}, {sub('v','b')}), "
               f"({sub('t','a')}, {sub('v','a')})<br>gap {i('g')} = {sub('t','a')} − {sub('t','b')}",
               fill="#E8EEF9", stroke=BLUE, bold_title=f"Temporal {sub('v','T')}")
    rp = d.box(185, 204, 170, 86, f"{i('m')} nearest stations known at {i('t')}:<br>deviation from their own "
               f"line over the same gap, IDW in space",
               fill="#E6F3F1", stroke=TEAL, bold_title=f"Residual {i('r')}")
    sp = d.box(370, 204, 170, 86, f"KNN-ST, {i('k')} = 4,<br>{sub('d','S')}/δ and |Δ{i('t')}|/τ,<br>weight α",
               fill="#FBEAEA", stroke="#A33", bold_title=f"Spatial {sub('v','S')}")
    dec = d.diamond(190, 312, 160, 58, f"station {i('s')} has a<br>known reading?", font=13)
    mix = d.box(0, 392, 300, 40, f"{i('v̂')} = {sub('β','b')} ({sub('v','T')} + γ {i('r')}) + (1 − {sub('β','b')}) {sub('v','S')}<br>"
                f"{i('b')} = gap bin of {i('g')}")
    fb = d.box(330, 392, 210, 40, f"{i('v̂')} = {sub('v','S')}")
    out = d.box(0, 456, W, 32, f"Estimate {i('v̂')} for every missing cell", fill="#EEEEEE")
    d.arrow(inp, sc)
    d.arrow(sc, val)
    d.arrow(val, tp, exit=(85 / W, 1), entry=(0.5, 0))
    d.arrow(val, rp, exit=(0.5, 1), entry=(0.5, 0))
    d.arrow(val, sp, exit=(455 / W, 1), entry=(0.5, 0))
    d.arrow(tp, dec, exit=(0.5, 1), entry=(0, 0.5), points=[(85, 341)])
    d.arrow(rp, dec, exit=(0.5, 1), entry=(0.5, 0))
    d.arrow(sp, dec, exit=(0.5, 1), entry=(1, 0.5), points=[(455, 341)])
    d.arrow(dec, mix, "yes", exit=(0.25, 0.75), entry=(0.5, 0), points=[(150, 380)])
    d.arrow(dec, fb, "no", exit=(0.75, 0.75), entry=(0.5, 0), points=[(435, 380)])
    d.arrow(mix, out, exit=(0.5, 1), entry=(150 / W, 0))
    d.arrow(fb, out, exit=(0.5, 1), entry=(435 / W, 0))
    d.save(path)


if __name__ == "__main__":
    safe_v2_flow(os.path.join(HERE, "..", "diagrams", "safe_flow.drawio"))
    safe_flow(os.path.join(HERE, "..", "..", "paper_revised", "figures", "safe_flow.drawio"))
