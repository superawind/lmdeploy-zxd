## 1、模型转换
### 1.1 在线格式转换，转成可以使用TurboMind格式，可以使用TurboMind进行推理
** 直接形成一个对话窗口 **

lmdeploy chat turbomind /workspace/data/model/llama/Llama-2-7b-hf --model-name llama


### 1.2 离线转换
** convert 后面必须跟模型名字，且这个名字lmdeploy必须支持，否则会报错 **

** lmdeploy convert 模型名称  模型路径 ** 

lmdeploy convert llama  /workspace/data/model/llama/Llama-2-7b-hf

lmdeploy lite calibrate \
  --model /workspace/data/model/llama/Llama-2-7b-hf \
  --calib_samples 128 \
  --calib_seqlen 2048 \
  --work_dir ./quant_output


### kv 量化后推理， 

lmdeploy chat turbomind ./workspace



