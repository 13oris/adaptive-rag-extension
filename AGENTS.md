Keep the upstream checkout pristine and cite its pinned commit. Run tests from
the project root with `python -m unittest discover -s tests -v`. Keep data,
checkpoints, and credentials out of Git. Preserve published prediction files,
keep outcome-derived silver labels out of classifier predictions, and compare
alternative selectors only after validating baseline inputs and scoring.
