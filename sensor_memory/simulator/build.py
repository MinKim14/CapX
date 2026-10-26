#!/usr/bin/env python3
"""Assemble the self-contained simulator page.

    python build.py            -> bench.html (src/head.html + src/body.html + payload + app.js)
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, "src")
rd = lambda n: open(os.path.join(src, n), encoding="utf-8").read()

page = (rd("head.html") + "\n" + rd("body.html") + "\n"
        + '<script id="payload" type="application/json">' + rd("payload.json") + "</script>\n"
        + "<script>\n" + rd("app.js") + "\n</script>\n")
out = os.path.join(here, "bench.html")
open(out, "w", encoding="utf-8").write(page)
print(f"wrote {out} ({len(page) / 1024:.0f} KB)")
