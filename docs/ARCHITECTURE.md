# AIML-FIS System & Model Architecture

```
                        Input Photograph (RGB)
                       ┌──────────┴──────────┐
                       ▼                     ▼
      Multi-Scale CNN Backbone        Differentiable Forensic Stem
      (ResNet / EfficientNet-B4 /     • Fixed SRM 5×5 high-pass bank (15 ch)
       ConvNeXt via timm)             • Learnable Bayar constrained conv (6 ch)
      [c1 /4, c2 /8, c3 /16, c4 /32]  • 2D FFT radial high-pass residual (3 ch)
                       │              • Sobel edges (3 ch) + Local noise var (3 ch)
                       │              [f1 /4, f2 /8, f3 /16]
                       └──────────┬──────────┘
                                  ▼
                Gated Cross-Stream Multi-Scale Fusion (CS-MFF)
                (learned per-pixel gate blending semantic + residual + CBAM)
                                  │
                                  ▼
                Global Transformer Context Encoder
                (2D sinusoidal pos-enc + Multi-Head Self-Attention at /16 & /32)
                                  │
                                  ▼
                Attention-Gated Top-Down Decoder + FPN Fusion
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                        ▼                        ▼
   Mask + Boundary Head    Authenticity Head      Manipulation Type Head
   • Pixel logits (H×W)    • Authentic/Manip      • 9-class taxonomy
   • Aux edge band logits  • Energy OOD score     • Open-set abstention
   • Tri-map + post-proc   • Calibrated Uncertain   ("unknown_other" floor)
```

## Supported Research & Benchmark Configurations
1. `unet` — Encoder-decoder U-Net baseline (`ml/models/segmentation.py`)
2. `unetpp` — Nested dense skip-pathway U-Net++
3. `attention_unet` — Additive Attention-Gate U-Net
4. `deeplabv3plus` — ASPP multi-dilation + low-level edge decoder
5. `fpn` — Feature Pyramid Network decoder
6. `transformer_seg` — Hierarchical Swin/ViT Transformer + All-MLP FPN decoder
7. `aimlfis_hybrid` — Proposed dual-stream CNN + Forensic + Transformer Multi-Task network (`ml/models/hybrid_model.py`)

For full GPU research runs, swap `--backbone resnet18` to `resnet50`, `efficientnet_b4`, `convnext_small`, or `swin_small` with zero code changes.

## Combined Training Objective (`ml/losses/losses.py`)
$$L_{\text{seg}} = \lambda_1 L_{\text{BCE}}(\text{pos\_weight}) + \lambda_2 L_{\text{Dice}} + \lambda_3 L_{\text{Focal}} + \lambda_4 L_{\text{Boundary}} + \lambda_5 L_{\text{Tversky}}$$
$$L_{\text{total}} = L_{\text{seg}} + \lambda_{\text{baux}} L_{\text{boundary\_aux}} + \lambda_{\text{auth}} L_{\text{CE,auth}} + \lambda_{\text{type}} L_{\text{CE,type}}$$
