## `custom device`子图执行器接入设计

### 1. 背景</br>

相对于动态图按一行行代码解释执行，`PaddleInference`原生推理或者`Paddle`训练使用动转静后，框架能够获取模型的整张计算图，即拥有了全局视野。因此可以通过“图优化”的手段，借助算子融合等技术对计算图进行局部改写，替换为更高效的计算单元。一方面减少了`kernels`的数量以减少调度的开销；另一方面，底层硬件执行整图或者融合`kernels`相对于执行多个小`kernels`能显著减少数据换入换出的`IO`开销。</br>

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
#### 3.1 CustomEngineInstruction的数据设计
执行阶段的CustomEngineInstruction继承自InstructionBase，包含基本的Operation、ValueExecutionInfo等成员，新增子图的执行引擎相关成员：
```c++
class CustomEngineInstruction : public InstructionBase {
 public:
  typedef void (*DeletePtr)(void*);
  CustomEngineInstruction(size_t id,
                          const phi::Place& place,
                          ::pir::Operation* op,
                          const ValueExecutionInfo* value_exec_info);

  ::pir::Operation* Operation() const override { return op_; }
  ValueExecutionInfo* ValueExecInfo() { return value_exec_info_; }
  void * CustomEngine() { return custom_engine_; }

  void Run() override;

  const std::string& Name() const override { return op_name_; }

  void SetCustomEngine(void* custom_engine) { custom_engine_ = custom_engine; }
  void SetCustomEngineDeleter(DeletePtr custom_engine_deleter) {
    custom_engine_deleter = custom_engine_deleter;
  }

  ~CustomEngineInstruction() override {
    if (custom_engine_deleter_) {
      custom_engine_deleter_(custom_engine_);
    }
  }

 private:

  // 其他的成员函数和成员变量

  std::string op_name_ = "pd_op.custom_engine";
  phi::Place place_;
  ::pir::Operation* op_{nullptr};  // not owned

  ValueExecutionInfo* value_exec_info_;  // not owned

  void *custom_engine_{nullptr};  // not owned
  DeletePtr custom_engine_deleter_{nullptr}; 
};
```
构造函数中初始化子图引擎：
```c++
CustomEngineInstruction::CustomEngineInstruction(
    size_t id,
    const phi::Place &place,
    ::pir::Operation *op,
    const ValueExecutionInfo *value_exec_info)
    : InstructionBase(id, place), value_exec_info_(value_exec_info) {
  op_ = op;
  place_ = place;
  auto op_attributes = op->attributes();

  VLOG(6) << "Start build custom engine";
 
  // 属性处理、图处理等逻辑

  phi::DeviceManager::GetDeviceWithPlace(place)->CustomEngineBuilder(*this);

  // 其他逻辑

  VLOG(6) << "Finish build custom engine";
}
```
执行：
```c++
void CustomEngineInstruction::Run() {
  phi::DeviceManager::GetDeviceWithPlace(place_)->CustomEngineRun(*this);
}
```
#### 3.2 DeviceInterface的数据设计
custom device注册实现子图引擎的builder和run接口
```c++
void CustomEngineBuilder(CustomEngineInstruction *instruction) {
  // CustomEngineInstruction派生自InstructionBase类
  // op为CustomEngineOp，从op属性可以获取program、输入输出等，value_exec_info包含Scope/var等， 
  // 返回编译的二进制包装，由CustomEngineInstruction对象保存指针，执行时需要作为Run的参数
  // 返回deleter，CustomEngineInstruction析构时如果deleter非空调用deleter进行环境清理

  // 1. 获取信息
  auto op = instruction->Operation();
  auto value_exec_info = instruction->ValueExecInfo();

  auto op_attributes = op->attributes();
  auto program = op_attributes.at("custom_op_program");
  auto builder = std::make_shared<GcuBuilder>();
  
  // 2. Program转换到内部Graph
  ConvertProgram(program, builder);

  // 3. 编译成可执行文件
  auto exec = CompileExecutable(builder);

  // 4. 包装、管理 GcuExecutable
  auto manger = GetEngineManger();
  auto gcu_engine = new GcuEngine(key, op, exec, ...);
  manger.Manger(gcu_engine);

  // 5. 返回
  deleter = [](void *ptr) {
     ...
  };
  instruction->SetCustomEngine(gcu_engine);
  instruction->SetCustomEngineDeleter(deleter);
}

void CustomEngineRun(CustomEngineInstruction *instruction) {
  // CustomEngineInstruction派生自InstructionBase类

  // 1. 获取信息
  auto dev_ctx = reinterpret_cast<const phi::CustomContext &>(instruction->DeviceContext());
  auto dev_place = dev_ctx.GetPlace();
  auto stream = dev_ctx.stream();
  auto value_exec_info = instruction->ValueExecInfo();
  const paddle::framework::Scope &scope = *(value_exec_info->GetScope());
  auto gcu_engine = instruction->CustomEngine();
  
  // 2. RunGraph
  RunGraph(gcu_engine, value_exec_info, stream);
}
```
### 4. `PaddlePaddle`对外暴露接口

注册接口
```c++
struct CustomEngineParams {
    size_t size;
    C_CustomEngineInterface* interface;
}

struct CustomEngineLowerParams {
    void *ir_ctx;
    void *operator;
    void *kernel_key;
    void *place;
    void *map_op_pair;
    void *map_value_pair;
    void *block;
}
struct C_CustomEngineInterface {
    size_t size;
    C_Status ( *custom_engine_builder) (void *instruction);
    C_Status ( *custom_engine_run) (void *instruction);
    C_Status ( *custom_engine_op_lower_kernel) (CustomEngineLowerParams* lower_params);
    // char* (*custom_engine_op_name)();
    // char* (*custom_engine_op_attribute_name)();
    // uint32_t (*custom_engine_op_attribute_num)();
    // C_OpInfoTuple (*custom_engine_op_get_op_info)();
    // void (*custom_engine_op_verify_sig)();
    // C_Operation (*custom_engine_op_build)(); // 参数待对⻬，需要input, attributes, 
    //              output_types, opInfo 调用通用的create 函数即可，额外的参数看硬件需求。
    // void (*custom_engine_op_attach_trait)(vector<std::string>); // 为OP注册特征
    // void (*custom_engine_op_attach_interface)(vector<std::string>); // 为OP注册接口
}
InitPluginCustomEngine (CustomEngineParams* )  
```
lower过程：
```c++
void HandleForCustomEngineOp(
    pir::IrContext* ctx,
    pir::Operation* op_item,
    const phi::KernelKey& kernel_key,
    const phi::Place place,
    std::unordered_map<pir::Operation*, pir::Operation*>* map_op_pair,
    std::unordered_map<pir::Value, pir::Value>* map_value_pair,
    pir::Block* block) {
  CustomEngineLowerParams lower_params(ctx, op_item, &kernel_key, &place, map_op_pair, map_value_pair, block);
  phi::DeviceManager::GetDeviceWithPlace(place)->CustomEngineOpLowerKernel(&lower_params);
}

```

