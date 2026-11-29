# Release status

Verified on 30 November 2026, version 0.1.0.

| Channel | Status |
|---|---|
| GitHub | Published at [selimyaman/protectbayes-python](https://github.com/selimyaman/protectbayes-python) |
| Documentation | Published at [GitHub Pages](https://selimyaman.github.io/protectbayes-python/) |
| Local tests | 29 passed with ArviZ 1.3.0; 29 passed with 0.22.0 |
| R/Python parity | 34 parameter distributions checked in four scenarios |
| Distributions | Wheel and sdist built; metadata checks passed |
| Cross-platform CI | Running; see Actions for verified per-commit results |
| PyPI | Not published: account sign-in / publisher authorization required |

PyPI is the Python Package Index. A publication workflow is prepared at
`.github/workflows/publish.yaml`, but no token is configured and the available
browser is signed out. The package is installable from GitHub now. PyPI
availability will be recorded only after upload confirmation.

To authorize trusted publishing, sign in to PyPI and add a pending GitHub
publisher with project `protectbayes`, owner `selimyaman`, repository
`protectbayes-python`, workflow `publish.yaml`, and environment `pypi`.
Then dispatch the **Publish to PyPI** workflow. The workflow tests and builds
before uploading. Signing in and authorizing publishing are separate steps.
