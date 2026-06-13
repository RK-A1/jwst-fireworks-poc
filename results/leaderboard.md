| Model | Serving | Acc | Wgt F1 | Mean conf | Calib err | p50 ms | p95 ms | $/1k imgs |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| `kimi-k2p6` | serverless | 50.0% | 49.8% | 97% | 47.3% | 11090 | 33489 | $2.365 |
| `kimi-k2p5` | serverless | 47.5% | 47.2% | 95% | 47.9% | 2230 | 4874 | $1.067 |
| **ResNet50 (baseline)** | local GPU | **82.4%** | 82.2% | — | — | — | — | $0.000 |
