# ARIS research record

The project used [Auto-Research-In-Sleep, revision cc50a8d9](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96), following the modular Markdown skills in its Codex pack. The output is a course paper typeset with [CVPR 2026 v1](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f). The project did not run the full cross-family submission-certification pipeline.

## Decision trail

| Stage | Work and evidence |
|---|---|
| Literature and novelty | Surveyed shift sensitivity, double JPEG, block detection and frozen restoration. A fresh same-family review supported a controlled diagnostic. See [IDEA_REPORT.md](IDEA_REPORT.md). |
| Design | The initial [plan](EXPERIMENT_PLAN.md) specified matched padding, a detector benchmark and a wider neural comparison. The [extension](EXTENSION.md) records additional planned tests. Both describe intent. See the [completion ledger](EXPERIMENT_TRACKER.md) for actual runs. |
| Implementation review | Checked signs, decoded crop identity, correct conditioning, image hashes, metrics and isolation of the clean target. The pending fourth weight hash was resolved before the five-configuration pilot. |
| Measurements | The archive preserves 12 original files, including the runtime log. No incomplete result file is included. The two complete DRUNet sweeps, detector tables and Classic5 pilot support the final scope. |
| Experiment audit | A fresh same-family reviewer confirmed data provenance, dimensions, pairings and numbers. Overall assessment was WARN on scope. Neither general blind restoration nor a specific causal training mechanism is established. |
| Result to claim | The planned large-scale FBCNN claim remains untested. The narrower result for the supplied-quality JPEG DRUNet is supported as an exploratory observation. We report both the center comparison and the wrong-placement mean. |
| Figures and manuscript | Plotted measured surfaces, paired gains and detector failures, then generated LaTeX rows from analysis CSVs. Four figures, six tables and fifteen cited works. |
| Paper and citation review | Review distinguished scores from saved images, fixed the Classic5 file type and clarified which input contains the quality factor. The exact threshold and DC exclusion are credited to ZERO. Detector errors are broken down by affected axes. |
| Verification | The original ARIS helpers recorded run state, resolved reviewer routes and checked evidence existence. Results in [evidence.json](evidence.json) use entire CSV records so that a rounded number is coupled to its quality, method or metric. These are existence checks. The standalone verifier recomputes the core comparisons. |

## Scope of assurance

The initial ARIS reviews used fresh Codex contexts from the same model family. The [revision note](REVISION.md) records a later two-round critique of a summary by Gemini 4 Carbon in Antigravity. This follow-up did not certify the manuscript or change the original provisional decisions. Local ARIS helper scripts used include `reviewer_route.py`, `run_state.py` and `evidence_check.py`. The run ID is `grid`. The deterministic checks concern files and numbers exclusively. The public code package contains no credentials, raw reference images or third-party checkpoints.

For the measured evidence a lossless copy of the numerical rows, the verification program and full source identifiers are supplied. The research notes are summaries of decisions and limitations. The archived reviewer judgments retain the scope warning.
