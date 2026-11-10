# Open questions — Role 2

Every decision still "default" in the master prompt (Section 0), plus questions found while generating the code. Close each one by recording the answer, who decided and the date.

| # | Question | Owner | Default used now | Impact if the default is wrong | Answer / date |
|---|---|---|---|---|---|
| 1 | Python / TensorFlow / Keras versions | All | TF 2.16+ with Keras 3 (`import keras`) | Keras 2 saves `.h5` and imports differently; code warns if Keras < 3 | |
| 2 | Training hardware | All | Colab GPU | Speed, batch size, benchmark numbers | |
| 3 | Input size | Roles 1 + 2 | 224 × 224 | Faint distant smoke may shrink to a few pixels; changes the extractor and speed | |
| 4 | Aspect-ratio handling (frames are 1536 × 2048 or 2048 × 3072) | Role 1 | `pad` | `stretch` distorts plume shape; `crop` may cut off smoke at the edges | |
| 5 | Pixel range and where scaling happens | Role 1 | [0, 1], in the pipeline | Scaling twice or never ruins training (config refuses both) | |
| 6 | Do FIgLib frames carry burned-in text (camera name, clock)? | Roles 1 + 2 | No crop (0 / 0) | The CNN could learn the clock or camera instead of smoke (course CNN-1 p.26) | |
| 7 | Clean-data folder | Role 1 | `/content/drive/MyDrive/SEIS764-Wildfire/data/processed` | The program asks at run time if wrong | |
| 8 | Manifest file name and location | Role 1 | `images.csv` in the folder or `manifests/` | Program asks; give the CSV directly | |
| 9 | Separate splits file? | Role 1 | None (manifest `split` column) | Use `--splits` if Role 1 delivers one | |
| 10 | Copy data to local disk in Colab? | Team | Ask at run time | Drive reads are slow (course CNN-2 p.18) | |
| 11 | Dataset version tag | Role 1 | `DATASET_VERSION.txt`, else "unversioned" | Without a tag, runs are traceable only by fingerprint | |
| 12 | Model output folder | PM | `/content/drive/MyDrive/SEIS764-Wildfire/models/cnn` | Off Colab, falls back to `local_models/cnn` | |
| 13 | Split names | Role 1 | `train`, `validation`, `test` | Data check stops if they differ ("no usable rows") | |
| 14 | Exact spelling of `quality_status` values | Role 1 | `valid` | **If Role 1 uses another word, every row is filtered out**; the summary shows it | |
| 15 | Allowed `label_status` values | Role 1 | `verified`, `provisional` | Including `provisional` adds rows with less certain labels | |
| 16 | Is Role 1's TensorFlow pipeline ready to import? | Role 1 | No; fallback loader used | Two loaders could drift apart; switch with `data.use_role1_pipeline` | |
| 17 | Checkpoint-selection metric | Role 3 | `val_loss` (min) | `val_pr_auc` may suit an early-detection goal better | |
| 18 | Early-stopping patience | Role 3 | 5 | Too short stops while still improving (NN-6 p.7) | |
| 19 | **Role 5 weights option (1 / 2 / 3)** | Roles 2 + 5 | Undecided; all three supported | Changes what the A-vs-B comparison means; must be disclosed | |
| 20 | **Extractor freeze date** | Roles 2 + 5 | TBD | Late design changes break Role 5's work | |
| 21 | Inference-timing hardware and who measures | Team | Whatever runs the benchmark | Speeds are only comparable on the same hardware | |
| 22 | Class weights | Role 3 | None (data ≈ 50/50) | Weighting smoke raises recall and lowers precision | |
| 23 | Data augmentation | Role 1 | Off | Flips only when on; other augmentations need a team decision | |
| 24 | Hard-negative subset (clouds, fog, haze, dust) | Team | Not tagged | The research question on look-alikes cannot be answered without it | |
| 25 | Who chooses the final threshold | Role 6 | 0.5 for validation plots only | Threshold must come from validation, never test | |
| 26 | Same tuning budget for Models A and B? | Roles 3 + 5 | Not agreed | The better-tuned model may win for the wrong reason | |
| 27 | Number of seeds for the final comparison | Team | 1 (seed 42) | One run can mislead; 3 seeds suggested | |
| 28 | Batch size Role 5 can afford with 5 frames | Role 5 | Unknown | Below 8, BatchNorm is discouraged (CNN-2 p.25); may force `use_batchnorm: false` in both models | |
| 29 | Where Role 1's code lives (`src/preprocessing`) | Role 1 | Not in this package | The Role 2 code does not create that folder | |

## Questions to bring to the next team meeting

1. Role 1: the exact `quality_status` spelling, split names, and whether `DATASET_VERSION.txt` will exist.
2. Role 1: do the images show text overlays? (Look at 10 frames from different cameras.)
3. Role 5: which weights option, and what batch size fits in Colab memory?
4. Team: input size and freeze date for `extractor_v1`.
5. Team: who tags the clouds / fog / haze / dust subset, and how it is documented.
