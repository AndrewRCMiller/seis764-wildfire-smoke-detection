# Role 2 CNN — layer shapes

## Expected layers (computed from the config)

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

**Total parameters: 303,761**
