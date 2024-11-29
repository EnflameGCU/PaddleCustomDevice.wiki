## `custom device`子图执行器接入设计

### 1. 背景</br>

相对于动态图按一行行代码解释执行，`PaddleInference`原生推理或者`Paddle`训练使用动转静后，框架能够获取模型的整张计算图，即拥有了全局视野。因此可以通过“图优化”的手段，借助算子融合等技术对计算图进行局部改写，替换为更高效的计算单元。一方面减少了`kernels`的数量以减少调度的开销；另一方面，底层硬件执行融合`kernels`相对于执行多个小`kernels`能显著减少数据换入换出的`IO`开销。</br>
当前框架层面在获取整张计算图，并进行一系列诸如`CSE`等通用`pass`优化后，在`CPU/GPU/custom device`等硬件执行上，仍然是`kernel by kernel`的方式：

* 没有把子图传递给`custom device`，因此`custom device`无法获取全局视野，也便无法实现整图的编译加速；
* `Paddle`训练在动转静后没有开放自定义`pass`的注册接口，整网的差异性优化无法实现；</br>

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

### 3. `custom device`子图执行器接入设计
详细方案：[custom device 子图执行器接入机制](https://docs.qq.com/pdf/DWWViTWdjcHhmc1di)


### 4. 方案对`PaddlePaddle`及`PaddleCustomDevice`的需求

* `PadlePaddle`主框架接入的适配（根据方案）；
* `PaddleCustomDevice`需要看到`PIR`体系并能进行计算图增删改查操作；
* `PaddleCustomDevice`能获取到运行时的`Scope`等；
* 支持配置整网的`layout`以获取最佳加速效果，如`CV`类整网以`NHWC`数据格式执行；
* `GCU`整图加速方案需要有开关，可以方便隔离和调测。

