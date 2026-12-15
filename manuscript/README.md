# Building the paper

[Full version with Appendices A–J](../docs/full.pdf) · [Eight-page AAAI paper](camera-ready.pdf)

Use pdfLaTeX, BibTeX and latexmk from a current TeX Live distribution.
Run these commands here or open the corresponding file as the main document in Overleaf.

```sh
latexmk -pdf -halt-on-error qslb-full.tex
latexmk -pdf -halt-on-error qslb-camera-ready.tex
latexmk -pdf -halt-on-error qslb-technical-appendix.tex
```

- [qslb-full.tex](qslb-full.tex) selects the extended version and includes the main paper and appendices with one bibliography.
- [qslb-camera-ready.tex](qslb-camera-ready.tex) builds the eight-page proceedings paper. The first page links to both the implementation and the full version.
- [qslb-technical-appendix.tex](qslb-technical-appendix.tex) contains Appendices A–G and includes [qslb-experimental-appendix.tex](qslb-experimental-appendix.tex) for H–J. It also builds on its own.
- [qslb-references.bib](qslb-references.bib) is the shared bibliography.

Edit the shared sources once. The standalone builds import labels from the other
document when available and carry fallback numbers for isolated builds.
After changing section or theorem numbering, build both standalone documents
and check their fallback labels against the full build.

[Figures](Figures/) contains the exact PDFs used in the paper and the
[diagram source](Figures/signed-pool.tex). The [reproduction guide](../Documentation/reproducibility.md)
maps the five experimental figures and two tables to their data and scripts.

For an update, verify the PDFs before copying `qslb-full.pdf` to `../docs/full.pdf`
and `qslb-camera-ready.pdf` to `camera-ready.pdf`.
GitHub Pages serves the [stable paper URL](https://jiaruihub.github.io/qslb/full.pdf)
from the `docs` directory on `main`.
