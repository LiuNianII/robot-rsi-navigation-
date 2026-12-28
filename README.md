# Robot RSI: feedback-driven navigation harness

A reproducible, CPU-only robot navigation experiment. Train a small neural
policy by behavior cloning, freeze its weights, then improve its harness using
collision and revisit feedback, paired validation, and rollback.

The loop searches a finite configuration space. It does not rewrite its own
improvement algorithm and is not a real-robot deployment.

## Reproduce

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/robot_rsi.py --out results/reproduced
python src/audit.py --results results/reproduced
python src/confirm.py --reference results/reproduced
```

Python 3.10–3.12, NumPy and PyTorch. No GPU, LLM API or external simulator is
required. Defaults: 5 independently trained seeds, 12 candidate rounds,
60 validation maps and 120 test maps per seed.

## Reference results

| Method | Test success | Fresh-map confirmation |
| --- | --- | --- |
| Neural policy | 15.83% | 18.17% |
| Fixed hand-designed harness | 100.00% | 100.00% |
| Feedback-driven RSI | 98.00% | 99.17% |
| Equal-candidate random search | 98.50% | 98.50% |

The improvement over the neural baseline is large. The experiment does not
establish an advantage over random search, and the fixed harness is stronger.
The report preserves negative results, uncertainty and failure cases.

## Evidence

- [Full Chinese report](报告.md): review, protocol, results and limitations.
- `results/reference/`: trained policies, training curves, per-round JSON/JSONL
  histories, episode metrics, environment manifest and aggregate statistics.
- `checks.json`: unit tests, 240-candidate audit and full reproduction checks.
- `figures/`: logged-result plots and trajectory provenance.
- `literature/`: verified metadata and a study matrix for 17 papers.
- [Reproducibility protocol](REPRODUCIBILITY.md): seeds, metrics and caveats.

The `config` in each history record is the retained deployment state;
`candidate_config` is only the attempted change. In seed 0, revisit memory
improves completion but induces collisions, which leads to a safety-mask
proposal in the next round. Seed 1 records a useful repair rejected by an
overly conservative validation gate.

This project was prepared with AI assistance; reference numbers come from
actual local runs. Private submission forms and signatures are excluded.

## Trajectory trace archive

The three large seed-0 trajectory JSON files are losslessly compressed in
`results/reference/seed_0_trajectory_traces.zip`. All other episode metrics,
round histories, policies and summaries remain ordinary repository files.
Before rebuilding figures or auditing those three trajectory files, restore
them from the repository root:

```text
python -m zipfile -e results/reference/seed_0_trajectory_traces.zip .
```

## Printable table of contents

After building the report PDF, add a chapter TOC with verified page numbers and
internal links (optional dependencies in requirements-report.txt):

```text
python -m pip install -r requirements-report.txt
python src/build_report.py
python src/add_toc.py --body 报告.pdf --output 报告_含目录.pdf
```

The body PDF is preserved. Optional --front arguments place submission forms
before the TOC. Private forms are not included in this repository.
