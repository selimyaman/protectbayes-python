# Contributing

Read docs/mathematics.md before changing samplers. Keep the joint density,
conditional updates, R implementation and documentation consistent. Mathematical
changes need independent posterior integration or analytic moment tests, not
only implementation snapshots. Run pytest, ruff, build and twine check.

Preserve all three developers, both article citations and MIT licensing. Never
install dependencies during imports/tests, access the network at fit time, or
change the caller's global RNG. Retain original-scale coefficients and training
preprocessing. Report exact package versions and seeds with reproducible bugs.

Build the documentation with `python -m pip install markdown==3.11.4`,
Pandoc, and `python tools/build_docs.py`. This generates native MathML,
so the published formulas do not need a browser-side script. Regenerate
the gallery with `python tools/build_gallery.py` after installing `.[plot]`.
