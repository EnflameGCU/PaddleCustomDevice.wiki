# `PaddleX GCU`模型验证(目标检测/文本检测/文本识别)
## 1. 安装环境
参考[燧原GCU飞桨安装教程](https://github.com/PaddlePaddle/PaddleX/blob/develop/docs/other_devices_support/paddlepaddle_install_GCU.md)配置环境。
`paddlepaddle`和`paddle_custom_gcu`版本：
```bash
python -m pip install paddlepaddle==3.0.0.dev20241202 -i https://www.paddlepaddle.org.cn/packages/nightly/cpu/
python -m pip install paddle_custom_gcu==3.0.0.dev20241203 -i https://www.paddlepaddle.org.cn/packages/nightly/gcu/
```
## 2. 下载权重和推理模型
在`PaddleX`源码主目录下，创建`output`目录及对应的模型子目录`${MODEL_NAME}`
```bash
mkdir -p output && mkdir -p output/${MODEL_NAME} && mkdir -p output/${MODEL_NAME}/inference
```
参考[PaddleX模型列表（燧原 GCU）](https://github.com/EnflameGCU/PaddleX/blob/update_model_list/docs/support_list/model_list_gcu.md)下载训练模型和推理模型。
* 下载训练模型，用于`evaluate`，测试精度数据。训练模型存放路径：`PaddleX/output/${MODEL_NAME}`
* 下载推理模型，用于`predict`。推理模型解压后存放路径：`PaddleX/output/${MODEL_NAME}/inference`
