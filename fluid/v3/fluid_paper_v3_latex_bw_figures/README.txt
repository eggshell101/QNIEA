Fluid manuscript v3 package
===========================

Contents
- fluid_paper_complete.tex: LaTeX source converted from the supplied Word manuscript, with numbered display equations and an added expanded derivations appendix.
- fluid_paper_complete.pdf: compiled preview of the LaTeX source.
- figures_bw/figure_01_bw.png ... figure_07_bw.png: monochrome, contrast-adjusted, 2x-upscaled versions of the seven embedded raster figures from the supplied DOCX.

Important notes
- The original manuscript text, data values, and references were retained as far as the DOCX-to-LaTeX conversion allowed. A detailed derivation appendix was added for the continuum equations, capillary/inertial and viscous scales, nondimensionalization, Rayleigh–Plateau criterion, curvature, critical-scaling regression, POD, latent error propagation, variational circuit, and MSE calculation.
- The critical exponent fit still relies on three near-critical points (as stated in the manuscript); this is not evidence of a universal exponent.
- The reported 51.0% MSE reduction is an empirical result for the reported configuration, not proof of quantum advantage.
- Figure 4/6 captions were corrected to match the embedded plots.
- The grayscale figures are derived from raster images in the Word file. For final journal production, regenerate line plots from the original numerical data as vector PDF with distinct black line styles and markers; this package does not infer new data from pixels.
- Compile from this folder using: pdflatex fluid_paper_complete.tex
