# Layers of Glory

An online shelf of printed matter (books, magazines, ephemera, specimens) from Kirill Konstantinov's collection. Visitors browse, then request a scan or a loan.

## Prototype

`index.html` is a single static page: a shelf of spines at true relative scale (Shelf), a grid of covers (Grid) and a text list (Index). Clicking an item opens it: one image at a time, Request scan / Borrow, Information panel. Placeholders only for now. Real items will be flatbed scans (spine + front cover, one DPI for all).

Run locally:

    python3 -m http.server 4350

then open http://localhost:4350.
