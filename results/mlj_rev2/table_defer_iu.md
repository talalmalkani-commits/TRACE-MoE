| Model | Deferral score | Error, 5% deferred | Error, 10% | Error, 20% | Missed pos., 10% deferred |
|:---|:---|:-:|:-:|:-:|:-:|
| TRACE-MoE | Distance to threshold | 0.111 | 0.103 | 0.095 | 0.52 |
| TRACE-MoE | Predictive entropy | 0.098 | 0.079 | 0.048 | 0.82 |
| TRACE-MoE | Aleatoric | 0.098 | 0.079 | 0.048 | 0.82 |
| TRACE-MoE | Epistemic (MC dropout) | 0.105 | 0.089 | 0.071 | 0.80 |
| TRACE-MoE | Expert conflict | 0.108 | 0.097 | 0.080 | 0.71 |
| TRACE-MoE | Random | 0.124 | 0.124 | 0.125 | 0.57 |
| ConvNeXt-T | Distance to threshold | 0.111 | 0.101 | 0.088 | 0.62 |
| ConvNeXt-T | Predictive entropy | 0.098 | 0.077 | 0.053 | 0.87 |
| ConvNeXt-T | Aleatoric | 0.098 | 0.077 | 0.053 | 0.87 |
| ConvNeXt-T | Epistemic (MC dropout) | 0.102 | 0.086 | 0.064 | 0.81 |
| ConvNeXt-T | Random | 0.125 | 0.125 | 0.126 | 0.62 |