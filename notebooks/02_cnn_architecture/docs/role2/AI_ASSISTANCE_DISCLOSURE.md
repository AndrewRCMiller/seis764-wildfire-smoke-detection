# AI-assistance disclosure — Role 2

Prefilled with what the AI assistant produced. **Sections 3–6 are yours to complete**; the disclosure is only accurate once you have filled them in honestly.

## 1. Tool and date

| Item | Value |
|---|---|
| Tool | Claude (Anthropic), used through claude.ai |
| Dates | Nov 2026 (code and documentation generated Nov 9, 2026) |
| Input given to the AI | Role 2 master prompt v2 (written with AI help), team guide, course slides (CNN-1 to CNN-4, NN decks), FIgLib/SmokeyNet paper links |

## 2. What the AI generated

| Item | Files |
|---|---|
| Master prompt (with the student) | `Role2_CNN_Master_Prompt.md` (project file) |
| All source code | `run_role2.py`, `src/training/*.py`, `src/models/*.py`, `src/evaluation/*.py` |
| Configuration | `configs/cnn_baseline.yaml` |
| All tests and the synthetic test data generator | `tests/*.py` |
| All documentation | `docs/role2/*.md`, `docs/role2/minimal_cnn_example.py` |
| Diagram | `results/figures/architecture_mermaid.*`, `architecture_shapes.md` |
| Packaging | `requirements-role2.txt`, `.gitignore.role2` |

What the AI ran: the non-TensorFlow tests (41 passed, 20 skipped) and launcher checks on synthetic data. It could not install TensorFlow, so **no model was built or trained by the AI**, and it produced **no results on FIgLib**.

## 3. What I reviewed and changed (fill in)

| File / function | What I checked | What I changed and why |
|---|---|---|
| | | |

## 4. What I verified myself (fill in)

| Check | Result | Date |
|---|---|---|
| `pytest -m "not slow"` in Colab | | |
| `pytest -m slow` in Colab | | |
| Hand-calculated parameter count matched Keras | | |
| First real training run (run ID) | | |
| I rewrote `minimal_cnn_example.py` without looking | | |

## 5. Team decisions (not AI decisions; fill in)

| Decision | Made by | Date |
|---|---|---|
| Input size | | |
| Weights option for Role 5 | | |
| Extractor freeze date | | |
| Threshold | | |

## 6. Suggested wording for the report (edit to match what you actually did)

> Code for the Role 2 CNN was drafted with the help of an AI assistant (Claude, Anthropic) from a specification we wrote. I reviewed, tested and modified the code: ________. All results reported were produced by our own runs; the AI produced no results.

Check the course's and the professor's AI-use policy for any required wording or format.
