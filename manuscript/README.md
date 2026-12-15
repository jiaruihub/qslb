# Building the paper

[Full version with Appendices A–J](../docs/full.pdf) · [Eight-page AAAI paper](camera-ready.pdf)

Use pdfLaTeX, BibTeX and latexmk from a current TeX Live distribution.
Run these commands here or open the corresponding file as the main document in Overleaf.

```sh
latexmk -pdf -halt-on-error full.tex
latexmk -pdf -halt-on-error AnonymousSubmission2027_latest.tex
latexmk -pdf -halt-on-error TechnicalAppendix2027_latest.tex
```

- [full.tex](full.tex) selects the extended version and includes the main paper and appendices with one bibliography.
- [AnonymousSubmission2027_latest.tex](AnonymousSubmission2027_latest.tex) is the named proceedings paper. The filename follows the shared Overleaf project. The first page links to both the implementation and the full version.
- [TechnicalAppendix2027_latest.tex](TechnicalAppendix2027_latest.tex) contains Appendices A–G and includes [experimental_appendix.tex](experimental_appendix.tex) for H–J. It also builds on its own.

Edit the shared sources once. The standalone builds import labels from the other
document when available and carry fallback numbers for isolated builds.
After changing section or theorem numbering, build both standalone documents
and check their fallback labels against the full build.

[Figures](Figures/) contains the exact PDFs used in the paper and the
[diagram source](Figures/signed-pool.tex). The [reproduction guide](../Documentation/reproducibility.md)
maps the five experimental figures and two tables to their data and scripts.

For an update, verify the PDFs before copying `full.pdf` to `../docs/full.pdf`
and `AnonymousSubmission2027_latest.pdf` to `camera-ready.pdf`.
GitHub Pages serves the [stable paper URL](https://jiaruihub.github.io/qslb/full.pdf)
from the `docs` directory on `main`.
