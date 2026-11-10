# Role 2 CNN — architecture

**Deliverables D1 and D2.** Model A in the team's research design: a CNN built from scratch that classifies one camera frame as smoke or no smoke. Its feature extractor is shared with Role 5's CNN-LSTM (Model B), so the comparison isolates the effect of time.

> Values below are computed from `configs/cnn_baseline.yaml` by `src/models/diagram.py`. The parameter totals were checked by tests run without Keras. **Keras's own count has not been run yet** (`pytest tests/test_cnn_model.py` in Colab confirms it).

## 1. Role in the research design

| | Model A — CNN (Role 2) | Model B — CNN-LSTM (Role 5) |
|---|---|---|
| Input | 1 frame | 5 consecutive frames |
| Feature extractor | `smoke_feature_extractor` (this document) | the same design (weights option agreed with Role 5) |
| Combines features with | Dense head | LSTM |
| Output | P(smoke) for the frame | P(smoke) for the final frame |

The research question (team guide) is whether temporal information improves early detection. Keeping the extractor identical means a difference between the models can be attributed to the temporal part, not to a different image model.

## 2. Input contract

| Item | Value | Source |
|---|---|---|
| Shape | 224 × 224 × 3 (configurable) | team guide Step 12 starting size |
| Resize | `pad`: shrink to fit, keep aspect ratio, pad with zeros | config `data.resize_mode` |
| Pixels | float32 in [0, 1], scaled **in the data pipeline** | config `data.pixel_range`; the model does not rescale |
| Channels | RGB (daytime color sequences only) | team guide Step 5 |
| Label | 1 = smoke (offset ≥ 0), 0 = no smoke | team guide Step 6 |

## 3. Diagram

![Architecture diagram](../../results/figures/architecture_mermaid.png)

`results/figures/architecture_mermaid.png` is rendered from the Mermaid text below. When Keras, pydot and Graphviz are installed, `python run_role2.py diagram` also writes Keras's own `architecture_full.png` and `architecture_extractor.png` (course NN-1 p.23).

```mermaid
flowchart TD
  IN["Input image<br/>224×224×3, pixels 0–1"]
  subgraph FE["Feature extractor (shared with Role 5)"]
    B1["Block 1: 2× (Conv 3×3, 16 → BN → ReLU)<br/>→ MaxPool 2×2 → 112×112×16"]
    B2["Block 2: 2× (Conv 3×3, 32 → BN → ReLU)<br/>→ MaxPool 2×2 → 56×56×32"]
    B3["Block 3: 2× (Conv 3×3, 64 → BN → ReLU)<br/>→ MaxPool 2×2 → 28×28×64"]
    B4["Block 4: 2× (Conv 3×3, 128 → BN → ReLU)<br/>→ MaxPool 2×2 → 14×14×128"]
    Z["z_code: GlobalAveragePooling2D<br/>→ 128 numbers"]
  end
  D0["head_dropout (rate 0.0)"]
  D1["head_dense_1: Dense 64, ReLU"]
  OUT["p_smoke: Dense 1, sigmoid<br/>→ P(smoke)"]
  IN --> B1 --> B2 --> B3 --> B4 --> Z --> D0 --> D1 --> OUT
```

## 4. Layers, shapes and parameters

Formulas (course CNN-2 p.43): output size = (W − K + 2P)/S + 1, so "same" padding keeps the size and 2×2 pooling halves it; conv parameters = (k·k·c_in + 1)·filters; BatchNorm = 4 per channel (gamma and beta trainable; moving mean and variance not trainable).

| Part | Layer | Type | Output shape | Parameters |
|---|---|---|---|---:|
| extractor | `frame` | Input | 224x224x3 | 0 |
| extractor | `b1_conv1` | Conv2D 3x3, same | 224x224x16 | 448 |
| extractor | `b1_bn1` | BatchNormalization | 224x224x16 | 64 |
| extractor | `b1_relu1` | ReLU | 224x224x16 | 0 |
| extractor | `b1_conv2` | Conv2D 3x3, same | 224x224x16 | 2,320 |
| extractor | `b1_bn2` | BatchNormalization | 224x224x16 | 64 |
| extractor | `b1_relu2` | ReLU | 224x224x16 | 0 |
| extractor | `b1_pool` | MaxPooling2D 2x2 | 112x112x16 | 0 |
| extractor | `b2_conv1` | Conv2D 3x3, same | 112x112x32 | 4,640 |
| extractor | `b2_bn1` | BatchNormalization | 112x112x32 | 128 |
| extractor | `b2_relu1` | ReLU | 112x112x32 | 0 |
| extractor | `b2_conv2` | Conv2D 3x3, same | 112x112x32 | 9,248 |
| extractor | `b2_bn2` | BatchNormalization | 112x112x32 | 128 |
| extractor | `b2_relu2` | ReLU | 112x112x32 | 0 |
| extractor | `b2_pool` | MaxPooling2D 2x2 | 56x56x32 | 0 |
| extractor | `b3_conv1` | Conv2D 3x3, same | 56x56x64 | 18,496 |
| extractor | `b3_bn1` | BatchNormalization | 56x56x64 | 256 |
| extractor | `b3_relu1` | ReLU | 56x56x64 | 0 |
| extractor | `b3_conv2` | Conv2D 3x3, same | 56x56x64 | 36,928 |
| extractor | `b3_bn2` | BatchNormalization | 56x56x64 | 256 |
| extractor | `b3_relu2` | ReLU | 56x56x64 | 0 |
| extractor | `b3_pool` | MaxPooling2D 2x2 | 28x28x64 | 0 |
| extractor | `b4_conv1` | Conv2D 3x3, same | 28x28x128 | 73,856 |
| extractor | `b4_bn1` | BatchNormalization | 28x28x128 | 512 |
| extractor | `b4_relu1` | ReLU | 28x28x128 | 0 |
| extractor | `b4_conv2` | Conv2D 3x3, same | 28x28x128 | 147,584 |
| extractor | `b4_bn2` | BatchNormalization | 28x28x128 | 512 |
| extractor | `b4_relu2` | ReLU | 28x28x128 | 0 |
| extractor | `b4_pool` | MaxPooling2D 2x2 | 14x14x128 | 0 |
| extractor | `z_code` | GlobalAveragePooling2D | 128 | 0 |
| head | `head_dropout` | Dropout 0.0 | 128 | 0 |
| head | `head_dense_1` | Dense, ReLU | 64 | 8,256 |
| head | `p_smoke` | Dense, sigmoid | 1 | 65 |

**Totals:** 303,761 parameters (302,801 trainable, 960 non-trainable). Feature extractor 295,440; head 8,321.

## 5. Design rationale (each choice tied to a course rule)

| Choice | Why | Course | Alternatives considered |
|---|---|---|---|
| Built from scratch, small (~0.3 M parameters) | Team specification; from-scratch CNNs need very large datasets, so keep the model small for ~40 k images | CNN-3 p.4; Intro p.17 | Pretrained backbone (not allowed for this role; transfer learning is common in industry and in SmokeyNet) |
| Conv → BN → ReLU | BN before the activation stabilizes and speeds up training | CNN-2 pp.21–25 | No BN (`use_batchnorm: false`): simpler, needed if batch < 8 |
| Conv, BN and ReLU as **separate** layers | Pre-ReLU feature maps stay available for visualization and Z-code extraction | CNN-4 p.7 | `Conv2D(activation='relu')`: hides the raw maps |
| Filters 16 → 32 → 64 → 128 | More pattern detectors as maps shrink; decreasing filters is a known mistake | CNN-2 p.13 | Wider (32 → 256) or narrower: Role 3 can test |
| Two 3×3 convolutions before each pool | Avoids premature downsampling (matters for faint, small smoke); two 3×3 layers see a 5×5 area with fewer weights | CNN-2 p.6; CNN-1 pp.29–30 | 5×5 first layer (course pattern); one conv per block (faster, less detail) |
| Max pooling 2×2 | Halves the map, keeps the strongest responses, tolerates small shifts | CNN-2 p.4 | Strided convolutions |
| Global average pooling → 128-number Z-code | Far fewer parameters than Flatten (1,901,201 total with Flatten vs. 303,761); pooled Z is the recommended input for another network such as an RNN | CNN-2 p.34; CNN-4 p.11 | Flatten (`global_pool: flatten`, comparison only; keeps position information) |
| Dense 128 → 64 → 1 | Gradual narrowing bottleneck | CNN-2 p.13; CNN-3 p.27 | Dense [128, 64], or no hidden dense layer |
| Dropout before the dense layer (rate 0.0 to start) | Baseline without regularization; Role 3 tunes it (course example uses 0.3) | CNN-2 pp.10, 34; NN-5 | L2 regularization |
| One sigmoid output + binary cross-entropy | Two classes → one probability; BCE is the logistic-regression log-loss | NN-3 pp.21, 26–28 | Two-neuron softmax (equivalent for 2 classes; course examples use it) |
| Adam, learning rate 0.001, batch 32, ≤ 30 epochs, early stopping | Team defaults (starting points) | team guide Step 20 | Role 3 tunes |
| Best checkpoint selected on `val_loss` | Never on accuracy | NN-3 p.20; NN-6 p.11 | `val_pr_auc` (mode max) |

## 6. Speed considerations

- Compute grows with the number of pixels: doubling both width and height is about 4× the work in every conv layer.
- A small parameter count does not guarantee fast inference; large inputs are expensive even with few weights. **Measure** with `python run_role2.py benchmark` and report the hardware.
- Compute is spread almost evenly across the blocks (about 137 million multiply-adds in block 1 and about 173 million in each of blocks 2–4; about 658 million in total at 224 × 224, my arithmetic). Each time the map halves in width and height, the filters double. Parameters, by contrast, are concentrated in block 4.

## 7. Risks and limitations

| Risk | Why it matters | How it is checked |
|---|---|---|
| Faint, distant smoke shrinks to a few pixels at 224 × 224 | Early detection depends on small plumes | Recall by minutes since visible smoke (`validate.py`); team decision on resolution or cropping |
| Time-of-day shortcut | In each sequence all no-smoke frames come before all smoke frames, so lighting changes with the label | `shortcut-check`; t-SNE colored by hour; feature maps |
| Burned-in text (camera name, clock) | A CNN can learn a timestamp (course CNN-1 p.26) | Not yet verified for FIgLib; `crop_top_px` / `crop_bottom_px` ready |
| Clouds, fog, haze, dust | Look-alikes cause false alarms | Needs a tagged subset of negatives (team decision) |
| Daytime color images only; Southern California HPWREN cameras | Results may not hold at night or elsewhere | State as a limitation |
| Not deployment-ready | Classroom research prototype; outputs support human reviewers | — |

## 8. Change log

| Date | Change | By |
|---|---|---|
| 2026-11-09 | Initial architecture generated from master prompt v2 (AI-assisted) | Role 2 + AI assistant |
