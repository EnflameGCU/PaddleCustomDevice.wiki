## 使用新`IR`在`GCU`下运行`PaddleDetection`推理模型的问题

### 1. 版本信息

| 芯片类型 | TopsPlatform版本 | PaddlePaddle | PaddleCustomDevice| PaddleDetection|
| :---: | :---: | :---: | :---: |  :---: |
| 燧原`S60` | `3.2.108` | `3.0.0.dev20241022` | `3.0.0b1+3.1.0.20241023` | `v2.7.0` |

### 2. 问题描述

#### 2.1 `python`端自定义`pass`无法使能【已有结论】

**问题现象**：新`IR`推理过程中无法使能`paddle.incubate.passes.ir.RegisterPass`注册的`custom`自定义`pass`。<br/>
**分析原因**：`AnalysisPredictor` 创建过程中会关闭`IrOptim`优化，相关[代码片段](https://github.com/PaddlePaddle/Paddle/blob/develop/paddle/fluid/inference/api/analysis_predictor.cc#L389C3-L398C4)。<br/>
**初步结论**：经沟通，相关功能官方开发中。<br/>

#### 2.2 算子校验失败【已修复】

**问题现象**：`reshape` `flatten` `logsumexp`等算子校验失败，如：

```bash
Traceback (most recent call last):
  File "/home/PaddleDetection/tests/../deploy/python/infer.py", line 1232, in <module>
    main()
  File "/home/PaddleDetection/tests/../deploy/python/infer.py", line 1165, in main
    detector = eval(detector_func)(
  File "/home/PaddleDetection/tests/../deploy/python/infer.py", line 107, in __init__
    self.predictor, self.config = load_predictor(
  File "/home/PaddleDetection/tests/../deploy/python/infer.py", line 1064, in load_predictor
    predictor = create_predictor(config)
RuntimeError: (PreconditionNotMet) op [pd_op.reshape] kernel output args (2) defs should equal op outputs (1)
  [Hint: Expected op_item->num_results() == output_defs.size(), but received op_item->num_results():1 != output_defs.size():2.] (at /paddle/paddle/fluid/pir/transforms/pd_op_to_kernel_pass.cc:2486)
```

**分析原因**：`ReshapeKernel`等带有`xshape`输出的`kernels`接口变更或者`logsumexp`属性类型变更等。<br/>
**初步结论**：`PaddleCustomDevice`中更新接口，[PR](https://github.com/PaddlePaddle/PaddleCustomDevice/pull/1423)。

#### 2.3 网络精度异常

**问题现象**：新`IR`推理流程跑通后推理精度异常。<br/>

1. `GCU`结果数据：

```bash
------------------------------------------
-----------  Model Configuration -----------
Model Arch: DETR
Transform Order:
--transform op: Resize
--transform op: NormalizeImage
--transform op: Permute
--------------------------------------------
save result to: output/gcu/RTDETR-R18VD/000000014439.jpg
Test iter 0
Start saving coco json files...
The bbox result is saved to output/gcu/RTDETR-R18VD/bbox.json
------------------ Inference Time Info ----------------------
total_time(ms): 2645.5, img_num: 1
average latency time(ms): 2645.50, QPS: 0.378000
preprocess_time(ms): 10.80, inference_time(ms): 2634.70, postprocess_time(ms): 0.00
```

2. 通过`export FLAGS_enable_pir_api=0`使用旧`IR`的结果数据（与`CPU`结果一致）：

```bash
------------------------------------------
-----------  Model Configuration -----------
Model Arch: DETR
Transform Order:
--transform op: Resize
--transform op: NormalizeImage
--transform op: Permute
--------------------------------------------
class_id:0, confidence:0.8953, left_top:[505.05,113.24],right_bottom:[596.93,271.61]
class_id:0, confidence:0.8343, left_top:[327.94,38.94],right_bottom:[347.89,80.83]
class_id:0, confidence:0.8296, left_top:[414.98,89.03],right_bottom:[507.00,284.84]
class_id:0, confidence:0.8154, left_top:[162.14,81.71],right_bottom:[198.24,166.13]
class_id:33, confidence:0.8138, left_top:[160.27,82.52],right_bottom:[394.59,343.30]
class_id:0, confidence:0.8039, left_top:[104.51,45.47],right_bottom:[127.17,93.49]
class_id:0, confidence:0.7587, left_top:[267.21,89.37],right_bottom:[298.93,169.68]
class_id:0, confidence:0.7336, left_top:[379.02,40.72],right_bottom:[395.00,83.86]
class_id:0, confidence:0.7299, left_top:[582.18,112.74],right_bottom:[612.18,178.06]
class_id:0, confidence:0.7193, left_top:[350.16,44.12],right_bottom:[366.92,98.51]
class_id:0, confidence:0.7072, left_top:[364.39,58.50],right_bottom:[381.87,114.46]
class_id:0, confidence:0.6197, left_top:[26.02,117.96],right_bottom:[59.50,153.69]
class_id:0, confidence:0.5603, left_top:[186.38,44.50],right_bottom:[200.03,61.24]
class_id:0, confidence:0.5251, left_top:[169.38,47.22],right_bottom:[179.07,61.19]
class_id:33, confidence:0.5241, left_top:[378.51,169.89],right_bottom:[620.81,196.75]
save result to: output/gcu/RTDETR-R18VD/000000014439.jpg
Test iter 0
Start saving coco json files...
The bbox result is saved to output/gcu/RTDETR-R18VD/bbox.json
------------------ Inference Time Info ----------------------
total_time(ms): 754.0, img_num: 1
average latency time(ms): 754.00, QPS: 1.326260
preprocess_time(ms): 12.00, inference_time(ms): 742.00, postprocess_time(ms): 0.00
```
**分析原因**：尚在分析中，可能和`inplace`操作相关<br/>
**相关log**：<br/>
[pir_debug.zip](https://github.com/user-attachments/files/17489267/pir_debug.zip)


#### 2.4 算子黑名单功能支持待完善

**问题现象**：某些场景设置`CUSTOM_DEVICE_BLACK_LIST`会导致`coredump`，如下网络：

```python
@paddle.jit.to_static(
    input_spec=[
        paddle.static.InputSpec([None, 32], "float32", "x"),
        paddle.static.InputSpec([None, 32], "float32", "y"),
        paddle.static.InputSpec([None, 32], "float32", "z"),
    ]
)
def func(x, y, z):
    x = x * y
    return x + y + z
```

设置`export CUSTOM_DEVICE_BLACK_LIST="elementwise_add"`将会产生`coredump`：

```bashbegin: RunInstructionBase OP id:4 name:pd_op.add_ type:kCpuSync runs on MainThread
Before: Place(cpu) Op(pd_op.add_), inputs:{z:[dtype=float;place=Place(gcu:0);dim=2, 32;lod={};], 0x385799f01729677274176180744_inner_var_6:[dtype=float;place=Place(cpu);dim=2, 32;lod={};]}, outputs:{0x385799f01729677274176180744_inner_var_6:[dtype=float;place=Place(cpu);dim=2, 32;lod={};, tmp_2:[dtype=;place=;dim=;lod={};]}.
I1023 17:54:34.186656 751167 phi_kernel_instruction.cc:214] Begin run op pd_op.add_ infer meta.
I1023 17:54:34.186662 751167 phi_kernel_instruction.cc:221] End run op pd_op.add_ infer meta.
I1023 17:54:34.186666 751167 phi_kernel_instruction.cc:225] Begin run op pd_op.add_ kernel.
Segmentation fault (core dumped)
```


