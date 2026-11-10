# Role 2 CNN architecture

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

Parameters: 303,761 total, 302,801 trainable, 960 non-trainable (BatchNorm moving statistics). Feature extractor: 295,440.
