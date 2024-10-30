## `GCU`整图编译加速的方式和要求

### 1. 背景</br>

相对于动态图按一行行代码解释执行，`PaddleInference`原生推理或者`Paddle`训练使用动转静后，框架能够获取模型的整张计算图，即拥有了全局视野。因此可以通过“图优化”的手段，借助算子融合等技术对计算图进行局部改写，替换为更高效的计算单元。一方面减少了`kernels`的数量以减少调度的开销；另一方面，底层硬件执行融合`kernels`相对于执行多个小`kernels`能显著减少数据换入换出的`IO`开销。</br>
当前框架层面在获取整张计算图，并进行一系列诸如`CSE`等通用`pass`优化后，在`CPU/GPU/custom device`等硬件执行上，仍然是`kernel by kernel`的方式：

* 没有把子图传递给`custom device`，因此`custom device`无法获取全局视野，也便无法实现整图的编译加速；
* `Paddle`训练在动转静后没有开放自定义`pass`的注册接口，整网的差异性优化无法实现；
* `PaddleInference`的自定义`pass`注册功能较为单一，`pass`实现只能完成基本的`op`替换，并且包含`reserved`输入的算子存在`patten`匹配不上的问题（当前`PIR`下自定义`pass`机制还在实现中）。</br>

于是，对于`GCU`或者其他`custom device`新硬件，可能需要`Paddle`框架开放更多的优化机制，实现静态图的差异性优化。

### 2. 当前流程概述

流程图：[program_run.pdf](https://github.com/user-attachments/files/17558043/program_run.pdf)


* `inference`的整图来自于模型文件和权重，动转静的整图来自于`layer`的`forward StaticFunction`（前向、反向分开）；
* 都有通用`pass`优化的过程；
* `inference`支持注册`custom_pass`；
* 执行链路都是 `InterpreterCore::Run -> PirInterpreter::Run -> RunInstructionBase::Run -> XXXInstruction::Run`
* `PirInterpreter`保存了`program`和`scope`；
* `Paddle`训练动转静前向的中间输出作为前向图的整图输出、前向的中间输出和权重参数作为后向的整图输入，变量数据保存在`scope`中；
  </br>

动转静`forward_program`例子：

```mlir
{
    (%0) = "builtin.parameter" [id:64] () {is_distributed:[false],is_parameter:[true],need_clip:[true],parameter_name:"linear_0.b_0",persistable:[true],stop_gradient:[false],trainable:[true]} : () -> builtin.tensor<10xf32>
    (%1) = "builtin.parameter" [id:65] () {is_distributed:[false],is_parameter:[true],need_clip:[true],parameter_name:"linear_0.w_0",persistable:[true],stop_gradient:[false],trainable:[true]} : () -> builtin.tensor<784x10xf32>
    (%2) = "pd_op.data" [id:66] () {dtype:(pd_op.DataType)float32,name:"args_0",place:(pd_op.Place)Place(undefined:0),shape:(pd_op.IntArray)[16,784],stop_gradient:[true]} : () -> builtin.tensor<16x784xf32>
    (%3) = "pd_op.abs" [id:67] (%2) {stop_gradient:[true]} : (builtin.tensor<16x784xf32>) -> builtin.tensor<16x784xf32>
    (%4) = "pd_op.full" [id:68] () {dtype:(pd_op.DataType)float32,place:(pd_op.Place)Place(cpu),shape:(pd_op.IntArray)[1],stop_gradient:[true],struct_name:"/Linear/",value:(Double)1} : () -> builtin.tensor<1xf32>
    (%5) = "pd_op.scale" [id:69] (%3, %4) {bias:(Float)1,bias_after_scale:true,stop_gradient:[true],struct_name:"/Linear/"} : (builtin.tensor<16x784xf32>, builtin.tensor<1xf32>) -> builtin.tensor<16x784xf32>
    (%6) = "pd_op.matmul" [id:70] (%5, %1) {stop_gradient:[false],struct_name:"/Linear/",transpose_x:false,transpose_y:false} : (builtin.tensor<16x784xf32>, builtin.tensor<784x10xf32>) -> builtin.tensor<16x10xf32>
    (%7) = "pd_op.add" [id:71] (%6, %0) {stop_gradient:[false],struct_name:"/Linear/"} : (builtin.tensor<16x10xf32>, builtin.tensor<10xf32>) -> builtin.tensor<16x10xf32>
    () = "builtin.shadow_output" [id:72] (%5) {output_name:"middle_0"} : (builtin.tensor<16x784xf32>) ->
    () = "builtin.shadow_output" [id:73] (%6) {output_name:"middle_1"} : (builtin.tensor<16x10xf32>) ->
    () = "builtin.shadow_output" [id:74] (%7) {output_name:"output_0"} : (builtin.tensor<16x10xf32>) ->
}
```

动转静`backward_program`例子：

```mlir
{
    ^kw:%kwarg_output_grad_0, %kwarg_middle_0, %kwarg_middle_1, %kwarg_linear_0.w_0, %kwarg_linear_0.b_0
    (%0, %1) = "pd_op.add_grad" [id:75] (%kwarg_middle_1, %kwarg_linear_0.b_0, %kwarg_output_grad_0) {axis:(Int32)-1,stop_gradient:[false,false]} : (builtin.tensor<16x10xf32>, builtin.tensor<10xf32>, builtin.tensor<16x10xf32>) -> builtin.tensor<16x10xf32>, builtin.tensor<10xf32>
    (%2, %3) = "pd_op.matmul_grad" [id:76] (%kwarg_middle_0, %kwarg_linear_0.w_0, %0) {stop_gradient:[false,false],transpose_x:false,transpose_y:false} : (builtin.tensor<16x784xf32>, builtin.tensor<784x10xf32>, builtin.tensor<16x10xf32>) -> <<NULL TYPE>>, builtin.tensor<784x10xf32>
    () = "builtin.shadow_output" [id:77] (%1) {output_name:"param_grad_0"} : (builtin.tensor<10xf32>) ->
    () = "builtin.shadow_output" [id:78] (%3) {output_name:"param_grad_1"} : (builtin.tensor<784x10xf32>) ->
}
```

### 3. `GCU`整图编译接入方案

#### 3.1 方案一：图优化接入</br>

不修改执行流程，在图优化流程替换掉整图，执行流程`lowering`到`custom_device_gcu`。</br>

* 框架新增`op`（或者注册`custom_op`）`GCURunProgramOP` 或者更为通用的 `CustomDeviceRunProgOp`，输入输出均为列表；
* `PaddlePaddle`新增`pass`，在所有通用图优化完成后（如`inference`的`OptimizeInferencePirProgram`最后），把计算图`lowering`到`custom device`（将整图替换成一个`GCURunProgramOP`，并将`program`、`attrs`等必要信息保存在`GCURunProgramOP`的属性中）；
* `custom_device_gcu`实现该`kernel`（或者自定义该`kernel`），`kernel`中类似于`PirRunProgramAPI`的操作，获取`program`、`program_id`、`context`（包含`scope`等）：
  * 首次执行`kernel`，获取`program`后执行`GCU`的图`parser`和优化、编译等流程，并缓存编译结果；
  * 后续执行`kernel`从`cache`获取编译的结果避免多次编译；
  * `launch`并更新输出到`scope`。

#### 3.2 方案二：执行器接入</br>

不修改图优化流程，在执行流程调用`custom_device_gcu`注册的接口</br>

* 设备拓展`device_ext`中新增执行接口`device_program_run`的注册，接口参数包括`program`、`scope`、输入输入等；
* 框架在`PirInterpreter::Run`中判断，`custom device`设备在满足一系列条件后调用`device_program_run`，即：原有流程 `InterpreterCore::Run -> PirInterpreter::Run -> RunInstructionBase::Run -> XXXInstruction::Run`变更为 `PirInterpreter::Run -> device_program_run`；
* `custom_device_gcu`注册并实现`device_program_run`；
* 在`device_program_run`中完成`program`的编译、缓存、`launch`等。

#### 3.3 方案对比

| 对比项 | 方案一 | 方案二 |
| :---: | :---: | :---: |
| 接入时机 | 图优化 | 执行器 |
| 修改图 | 是 | 否 |
| 修改点 | 新增`pass`、新增`op` | 新增接口、改变执行流程 |
| `inference`和`train`是否统一 | 图优化位置不统一 | 统一 |

### 4. 方案对`PaddlePaddle`及`PaddleCustomDevice`的需求

* `PadlePaddle`主框架接入的适配（根据方案）；
* `PaddleCustomDevice`需要看到`PIR`体系并能进行计算图增删改查操作；
* `PaddleCustomDevice`能获取到运行时的`Scope`等；
* 支持配置整网的`layout`以获取最佳加速效果，如`CV`类整网以`NHWC`数据格式执行；
* `GCU`整图加速方案需要有开关，可以方便隔离和调测。



