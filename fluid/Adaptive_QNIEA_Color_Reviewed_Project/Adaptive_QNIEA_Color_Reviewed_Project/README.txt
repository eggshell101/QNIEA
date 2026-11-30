Adaptive-QNIEA reviewed LaTeX package

Main manuscript: main.tex
Compiled manuscript: main.pdf
Figure assets: figures/
Available original code/data and the source theory document are included when found.

Compilation validation:
- Built with pdflatex via latexmk.
- 20-page PDF generated successfully.
- No LaTeX errors, undefined references, undefined citations, or missing figure files were found in the final compile log.
- Blue (#1F77B4) is used for reference/true data; orange (#FF7F0E) for predictions in the diagnostic comparisons.
- Eight classical/quantum diagnostic plots are explicitly captioned and discussed in the manuscript.
- All collected uploaded raster figure assets and alternate exports are retained in figures/ for traceability. Duplicate exports are not all inserted into the main text as separate figures, to avoid repetitive content and unnecessary page inflation.

Important scientific note:
The reported earlier aggregate MSE benchmark is kept distinct from the supplied current rollout plots unless their provenance confirms they are from the same code version and split. The current diagnostic plots visibly show prediction mismatches; the manuscript discusses them as limitations.
