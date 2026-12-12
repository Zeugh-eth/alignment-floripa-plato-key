"""HTML helpers for the Plato's Key Mac report: house style (warm paper, navy accent), dot-and-CI chart in inline SVG."""
import html

CSS = """
:root{--paper:#f2eee3;--card:#f6f2e7;--line:#ddd5c3;--ink:#1a2230;--muted:#5b6474;--accent:#1f3f6e;
--good:#1a6e4f;--goodbg:#e2efe6;--warn:#9a6200;--warnbg:#f6ead2;--bad:#a8342a;--badbg:#f5e1dc;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--grey:#8a8f99}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1040px;margin:0 auto;padding:40px 24px 80px}
h1,h2,h3{font-family:Georgia,"Times New Roman",serif;font-weight:600;letter-spacing:-.01em}
h1{font-size:34px;line-height:1.15;margin:6px 0 12px}h2{font-size:24px;margin:44px 0 10px;border-top:1px solid var(--line);padding-top:22px}
h3{font-size:18px;margin:24px 0 8px}
.eyebrow,.label{font:600 11px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;text-transform:uppercase;letter-spacing:.12em;color:var(--accent)}
.stand{font-size:18px;color:#2c3546;max-width:800px}.meta{font:12px ui-monospace,Menlo,monospace;color:var(--muted);margin:12px 0 24px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .big{font:600 25px/1.15 Georgia,serif;font-variant-numeric:tabular-nums;margin:6px 0}
.tile .sub{font-size:13px;color:var(--muted)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:1px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:14px 0}
.pill{display:inline-block;font:600 11px/1 ui-monospace,Menlo,monospace;padding:4px 7px;border-radius:999px;letter-spacing:.04em}
.good{color:var(--good);background:var(--goodbg)}.warn{color:var(--warn);background:var(--warnbg)}.bad{color:var(--bad);background:var(--badbg)}
.tbl{overflow:auto;max-height:560px;border:1px solid var(--line);border-radius:10px;background:var(--card);margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{position:sticky;top:0;background:#ece6d6;font:600 11px ui-monospace,Menlo,monospace;text-transform:uppercase;letter-spacing:.06em;color:#3a4355}
td.num{font-family:ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}
tr:hover td{background:#efe8d8}
ul{padding-left:20px}li{margin:4px 0}code{font:13px ui-monospace,Menlo,monospace;background:#ebe4d3;padding:1px 4px;border-radius:4px}
.chart{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0;position:relative}
.chart svg text{font:12px -apple-system,Helvetica,Arial,sans-serif;fill:var(--ink)}.chart .ax{fill:var(--muted)}
.tip{position:absolute;pointer-events:none;background:#1a2230;color:#f6f2e7;font:12px ui-monospace,Menlo,monospace;padding:6px 8px;border-radius:6px;display:none;white-space:nowrap}
.legend{font-size:12px;color:var(--muted);margin:2px 0 6px}.legend span{margin-right:14px}
.cap{font-size:12px;color:var(--muted);margin-top:4px}
"""

COLORS = {"own": "var(--s1)", "transfer": "var(--s2)", "random": "var(--s3)", "rev_transfer": "var(--s4)", "rev_own": "var(--grey)"}
NAMES = {"own": "Recipient's own direction (upper bound)", "transfer": "Donor direction via Plato's Key map",
         "random": "Random direction (control)", "rev_transfer": "Reversed transferred direction", "rev_own": "Reversed own direction"}

TIPJS = """<script>
document.querySelectorAll('.chart').forEach(function(c){var t=c.querySelector('.tip');
c.querySelectorAll('[data-tip]').forEach(function(m){m.addEventListener('mousemove',function(e){var r=c.getBoundingClientRect();
t.textContent=m.getAttribute('data-tip');t.style.display='block';t.style.left=(e.clientX-r.left+12)+'px';t.style.top=(e.clientY-r.top-28)+'px';});
m.addEventListener('mouseleave',function(){t.style.display='none';});});});
</script>"""


def esc(x):
    return html.escape(str(x))


def dot_ci_chart(rows, title, xlabel, caption, xmin=None, xmax=None, w=900, rowh=26):
    """rows: list of dict(label, kind, mean, lo, hi, group). Horizontal dot + 95% CI, zero line."""
    vals = [v for r in rows for v in (r["lo"], r["hi"], r["mean"])]
    lo = min(vals + [0]) if xmin is None else xmin
    hi = max(vals + [0]) if xmax is None else xmax
    pad = (hi - lo) * 0.06 or 0.1
    lo, hi = lo - pad, hi + pad
    left, right = 170, 30
    ngroups = len(dict.fromkeys(r.get("group") for r in rows))
    H = 40 + rowh * (len(rows) + ngroups) + 30
    X = lambda v: left + (v - lo) / (hi - lo) * (w - left - right)
    out = [f'<div class="chart"><div class="label">{esc(title)}</div>',
           '<div class="legend">' + "".join(f'<span><i class="dot" style="background:{COLORS[k]}"></i>{esc(NAMES[k])}</span>'
                                             for k in dict.fromkeys(r["kind"] for r in rows)) + '</div>',
           f'<svg viewBox="0 0 {w} {H}" width="100%" role="img" aria-label="{esc(title)}">']
    # grid ticks
    import math
    step = 10 ** math.floor(math.log10((hi - lo) / 4 or 1))
    for m in (1, 2, 5, 10):
        if (hi - lo) / (step * m) <= 6: step *= m; break
    t = math.ceil(lo / step) * step
    while t <= hi:
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="30" y2="{H-28}" stroke="#ddd5c3" stroke-width="1"/>'
                   f'<text class="ax" x="{X(t):.1f}" y="{H-12}" text-anchor="middle">{t:+.2g}</text>')
        t += step
    out.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="26" y2="{H-28}" stroke="#5b6474" stroke-width="1.5"/>')
    out.append(f'<text class="ax" x="{(left + w - right)/2:.0f}" y="18" text-anchor="middle">{esc(xlabel)}</text>')
    prev = None; k = 0
    for i, r in enumerate(rows):
        if r.get("group") != prev:
            yg = 40 + k * rowh + rowh / 2; k += 1
            out.append(f'<text x="8" y="{yg+6:.1f}" style="font-weight:600">{esc(r.get("group",""))}</text>')
            prev = r.get("group")
        y = 40 + k * rowh + rowh / 2; k += 1
        c = COLORS[r["kind"]]
        tip = f'{r["label"]}: {r["mean"]:+.3f} [95% CI {r["lo"]:+.3f}, {r["hi"]:+.3f}]'
        out.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="ax">{esc(r["label"])}</text>'
                   f'<rect x="0" y="{y-rowh/2:.1f}" width="{w}" height="{rowh}" fill="transparent" data-tip="{esc(tip)}"/>'
                   f'<line x1="{X(r["lo"]):.1f}" x2="{X(r["hi"]):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{c}" stroke-width="2" stroke-linecap="round" pointer-events="none"/>'
                   f'<circle cx="{X(r["mean"]):.1f}" cy="{y:.1f}" r="5" fill="{c}" stroke="#f6f2e7" stroke-width="2" pointer-events="none"/>')
    out.append('</svg><div class="tip"></div>' + f'<div class="cap">{caption}</div></div>')
    return "\n".join(out)


def table(headers, rows, num_cols=()):
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    body = ""
    for r in rows:
        body += "<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def md_table_to_html(md):
    lines = [l for l in md.splitlines() if l.strip().startswith("|")]
    if len(lines) < 2: return ""
    cells = lambda l: [c.strip() for c in l.strip().strip("|").split("|")]
    import re
    fmt = lambda c: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", re.sub(r"`(.+?)`", r"<code>\1</code>", esc(c)))
    return table(cells(lines[0]), [[fmt(c) for c in cells(l)] for l in lines[2:]])
