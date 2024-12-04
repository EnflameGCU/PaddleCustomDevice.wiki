# `PaddleX GCU`模型验证(目标检测/文本检测/文本识别)
**当前支持`evaluate`和`predict`**模式</b>
## 1. 安装环境
参考[燧原GCU飞桨安装教程](https://github.com/PaddlePaddle/PaddleX/blob/develop/docs/other_devices_support/paddlepaddle_install_GCU.md)配置环境。
`paddlepaddle`和`paddle_custom_gcu`版本：
```bash
python -m pip install paddlepaddle==3.0.0.dev20241202 -i https://www.paddlepaddle.org.cn/packages/nightly/cpu/
python -m pip install paddle_custom_gcu==3.0.0.dev20241203 -i https://www.paddlepaddle.org.cn/packages/nightly/gcu/
```

## 2. 下载权重和推理模型及对应数据集
在`PaddleX`源码主目录下，创建`output`目录及对应的模型子目录`${MODEL_NAME}`
```bash
mkdir -p output && mkdir -p output/${MODEL_NAME} && mkdir -p output/${MODEL_NAME}/inference
```
参考[PaddleX模型列表（燧原 GCU）](https://github.com/EnflameGCU/PaddleX/blob/update_model_list/docs/support_list/model_list_gcu.md)下载训练模型和推理模型。
* 下载训练模型，用于`evaluate`，测试精度数据。训练模型存放路径：`PaddleX/output/${MODEL_NAME}`
* 下载推理模型，用于`predict`。推理模型解压后存放路径：`PaddleX/output/${MODEL_NAME}/inference`</b>
参考[PaddleX模型列表（燧原 GCU）](https://github.com/EnflameGCU/PaddleX/blob/update_model_list/docs/support_list/model_list_gcu.md)中模型的说明下载对应数据集。如，存放在`PaddleX`源码主目录下新建的`dataset`目录。

## 3. 模型验证
### 3.1 目标检测
执行脚本：
执行方法：脚本置于PaddleX根目录，运行以下命令
```bash
bash test_obj_detection.sh -n PP-YOLOE_plus-L -m evaluate -d gcu:0
```
其中参数：
* -n  用于指定具体的模型，支持列表详见[PaddleX模型列表（燧原 GCU）](https://github.com/EnflameGCU/PaddleX/blob/update_model_list/docs/support_list/model_list_gcu.md)目标检测模块。当前为：`PP-YOLOE_plus-L/PP-YOLOE_plus-M/PP-YOLOE_plus-S/PP-YOLOE_plus-X/RT-DETR-H/RT-DETR-L/RT-DETR-R18/RT-DETR-R50/RT-DETR-X`
* -m  用于指定执行模式，支持`evaluate`和`predict`，默认为`evaluate`
* -d  用于指定设备，支持`gcu`和`cpu`，默认为`gcu:0`


