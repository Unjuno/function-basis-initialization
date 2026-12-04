# Research repository instructions

## Scope

Study function-conditioned activation/basis composition and internal weight/bias initialization. Network topology is a controlled condition, not a substitute for the research question. Do not claim a finite universal set of parameter elements.

## Evidence

- Preserve unsuccessful runs and raw metrics. Clearly distinguish facts, hypotheses and proposed experiments.
- Never select methods or tune settings using held-out test errors. Selectors may use only permitted training observations and frozen development data.
- Treat independent functions as statistical units; initialization seeds are nested repetitions.
- Record candidate-search costs separately from final-fit costs. Equal step counts are not equal wall-clock costs.
- Verify primary-source citations. Do not infer historical preregistration from a report's wording.
- Every published result needs configuration, task manifest, seeds, environment, exact source identity, raw records, and a reproduction command.

## Implementation

- Use float64 NumPy for this pilot; use unittest for essential numerical and data-isolation checks.
- Run `PYTHONPATH=src python -m unittest discover -s tests -v` before publishing numerical changes.
- Freeze experiment settings before evaluating held-out tasks. A protocol change requires a new experiment ID and explicit reason; do not overwrite completed results.
- Keep documentation in Japanese with an English project summary and primary literature links.
- Do not copy personal attachment metadata or private source files into this public repository.
