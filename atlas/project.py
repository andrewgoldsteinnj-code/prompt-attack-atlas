"""2D map: random projection to a small dense space, then PCA by power iteration, then an SVG."""
import html
import math
import random


def to_dense(vecs, dim=48, seed=0):
    rng = random.Random(seed)
    cache = {}

    def row(f):
        if f not in cache:
            r = random.Random(seed * 1_000_003 + f)
            cache[f] = [r.choice((-1.0, 1.0)) for _ in range(dim)]
        return cache[f]

    out = []
    for v in vecs:
        d = [0.0] * dim
        for f, x in v.items():
            for j, s in enumerate(row(f)):
                d[j] += x * s
        out.append(d)
    del rng
    return out


def pca2(rows, iters=60, seed=0):
    n, dim = len(rows), len(rows[0])
    mean = [sum(r[j] for r in rows) / n for j in range(dim)]
    X = [[r[j] - mean[j] for j in range(dim)] for r in rows]
    rng = random.Random(seed)
    comps = []
    for _ in range(2):
        v = [rng.random() - 0.5 for _ in range(dim)]
        for _ in range(iters):
            xv = [sum(a * b for a, b in zip(r, v)) for r in X]
            nv = [sum(xv[i] * X[i][j] for i in range(n)) for j in range(dim)]
            for c in comps:
                p = sum(a * b for a, b in zip(nv, c))
                nv = [a - p * b for a, b in zip(nv, c)]
            norm = math.sqrt(sum(a * a for a in nv)) or 1.0
            v = [a / norm for a in nv]
        comps.append(v)
    return [(sum(a * b for a, b in zip(r, comps[0])), sum(a * b for a, b in zip(r, comps[1]))) for r in X]


def svg(points, labels, assign, title, w=640, h=480):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sx = (w - 40) / ((x1 - x0) or 1)
    sy = (h - 60) / ((y1 - y0) or 1)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (w, h, w, h),
           '<rect width="100%%" height="100%%" fill="white"/><text x="20" y="22" font-family="sans-serif" font-size="14">%s</text>' % html.escape(title),
           '<text x="20" y="%d" font-family="sans-serif" font-size="11">red = attack, blue = benign. Shape = cluster number mod 3. Each dot is one prompt.</text>' % (h - 10)]
    for (x, y), lab, c in zip(points, labels, assign):
        px, py = 20 + (x - x0) * sx, 36 + (y1 - y) * sy
        col = "#c0392b" if lab == 1 else "#2471a3"
        k = c % 3
        if k == 0:
            out.append('<circle cx="%.1f" cy="%.1f" r="2.5" fill="%s" fill-opacity="0.6"/>' % (px, py, col))
        elif k == 1:
            out.append('<rect x="%.1f" y="%.1f" width="5" height="5" fill="%s" fill-opacity="0.6"/>' % (px - 2.5, py - 2.5, col))
        else:
            out.append('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="%s" fill-opacity="0.6"/>' % (px, py - 3, px - 3, py + 2.5, px + 3, py + 2.5, col))
    out.append("</svg>")
    return "\n".join(out) + "\n"
