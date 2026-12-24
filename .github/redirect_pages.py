# Copyright (C) 2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

"""Replace every HTML page of the built docs with a redirect, for the old GitHub Pages address."""

import sys
from pathlib import Path

NEW_URL = "https://docs.fgfm.dev/torch-cam/"

# The script keeps the query and #section; the meta tag covers search engines and browsers without JavaScript.
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TorchCAM documentation has moved</title>
<link rel="canonical" href="{url}">
<script>location.replace("{base}" + location.pathname.replace(/^\\/torch-cam\\/?/, "") + location.search + location.hash)</script>
<meta http-equiv="refresh" content="0; url={url}">
</head>
<body><p>This page has moved to <a href="{url}">{url}</a>.</p></body>
</html>
"""


def main(site: Path) -> None:
    pages = list(site.rglob("*.html"))
    if not pages:
        raise SystemExit(f"No HTML pages in {site}")
    for page in pages:
        path = page.relative_to(site).as_posix().removesuffix("index.html").replace("404.html", "")
        page.write_text(PAGE.format(url=NEW_URL + path, base=NEW_URL), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
