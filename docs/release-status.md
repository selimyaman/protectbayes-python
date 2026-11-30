# Release status

The table below records the **0.1.0 baseline** verified on November 30, 2026.
The GitHub development branch includes newer models and documentation; it is not
a PyPI release.

| Channel | Status |
|---|---|
| GitHub | Published at [selimyaman/protectbayes-python](https://github.com/selimyaman/protectbayes-python) |
| Documentation | Published at [GitHub Pages](https://selimyaman.github.io/protectbayes-python/) |
| Local tests | 29 passed with ArviZ 1.3.0; 29 passed with 0.22.0 |
| R/Python parity | 34 parameter distributions checked in four scenarios |
| Distributions | Wheel and sdist built; metadata checks passed |
| Cross-platform CI | Passed: Linux Python 3.10/3.12/3.14, Windows 3.12, macOS 3.13, and legacy ArviZ |
| PyPI | Not published: account sign-in / publisher authorization required |

PyPI is the Python Package Index. A publication workflow is prepared at
`.github/workflows/publish.yaml`, but no token is configured and the available
browser is signed out. The package is installable from GitHub now. PyPI
availability will be recorded only after upload confirmation.

Verified CI: [run 46319442366](https://github.com/selimyaman/protectbayes-python/actions/runs/46319442366).

To authorize trusted publishing, sign in to PyPI and add a pending GitHub
publisher with project `protectbayes`, owner `selimyaman`, repository
`protectbayes-python`, workflow `publish.yaml`, and environment `pypi`.
Then dispatch the **Publish to PyPI** workflow. The workflow tests and builds
before uploading. Signing in and authorizing publishing are separate steps.
