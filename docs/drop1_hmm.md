# Drop 1 — HMM foundation and filtering

This drop adds a discrete HMM for one aisle segment.

- Hidden states: `FREE`, `CONGESTED`, `BLOCKED`.
- Reports: `CLEAR`, `BUSY`, `STUCK`.
- Missing report: `None`, not a hidden state.
- `hmm.py`: model and probability-matrix validation.
- `filter.py`: forward filtering and risk-map output.
- `tests/test_hmm.py`: unit tests.
- `examples/run_hmm_demo.py`: illustrative demo.

The default probabilities are hand-set examples, not real warehouse measurements.
This drop does not include Baum–Welch, coupled HMM, multi-aisle simulation or
integration with WHCA*/ECBS.

Run:
```powershell
uv run pytest tests/test_hmm.py -q
uv run ruff check src/mapf_warehouse/probabilistic tests/test_hmm.py examples/run_hmm_demo.py
uv run python examples/run_hmm_demo.py
uv run pytest -q
uv run ruff check .
```

When a report is missing, the filter advances through the transition matrix
without an emission update. It never interprets missing data as `CLEAR`.
