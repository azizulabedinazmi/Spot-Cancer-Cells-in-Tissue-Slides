# Paper source

**Looking for the paper? Open [Spot-Cancer-Cells-Paper.pdf](../Spot-Cancer-Cells-Paper.pdf).**

This folder only holds the files the PDF is built from:

| Path | What it is |
|---|---|
| `main.tex` | the text |
| `figures/`, `generated/` | figures, numbers and tables written by the code |
| `logos/` | the ORCID logo |
| `references.bib`, `references_check.md` | the references and how each was checked |
| `preprint.sty`, `arxiv.sty` | the page style |

To rebuild, run `latexmk -pdf main.tex` here and copy `main.pdf` over `../Spot-Cancer-Cells-Paper.pdf`.
