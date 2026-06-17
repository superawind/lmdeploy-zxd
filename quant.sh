# 第一步，计算minmax
# lmdeploy lite calibrate \
#     /workspace/data/model/llama/Llama-2-7b-hf \
#     --calib-dataset "wikitext2" \
#     --calib-samples 128 \
#     --calib-seqlen 2048 \
#     --work-dir ./quant_output

# # 第二步，通过 minmax 获取量化参数
# lmdeploy lite kv_qparams \
#   --work_dir ./quant_output  \
#   --turbomind_dir ./workspace/triton_models/weights \
#   --num-tp 1  
# #   --kv-sym  \  # action='store_true' ,传入参数kv-sym默认就是true， 无需传入参数值，但是我们一般用False

# # 第三步，修改修改配置。也就是修改 weights/config.ini 文件，这个我们在《2.6.2 模型配置实践》中已经提到过了（KV int8 开关），只需要把 quant_policy 改为 量化bit 默认为8 即可

# ### kv 量化后推理， 
# lmdeploy chat turbomind ./workspace --quant-policy 8

# ## kv cache经过上述操作之后，貌似并没有节省显存，下面采用awq量化方式观察效果
# lmdeploy lite auto_awq \
#    /workspace/data/model/qwen/Qwen1.5-7B \
#   --calib-dataset 'wikitext2' \
#   --calib-samples 128 \
#   --calib-seqlen 1024 \
#   --w-bits 4 \
#   --w-group-size 128 \
#   --work-dir ./quant

# /code/zhaoxudong03/MoLA-main copy# 使用如下指令，自动转为turbomind格式，并且开启一个本地对话 设置quant-policy 是否对kv cache进行量化
# lmdeploy chat /code/zhaoxudong03/lmdeploy-zxd/internlm-test/quant --model-format awq --cache-max-entry-count 0.5 



export HF_MODEL=/workspace/data/model/qwen/Qwen1.5-7B
export WORK_DIR=Qwen1.5-7B-int4

lmdeploy lite auto_awq \
   $HF_MODEL \
  --calib-dataset 'wikitext2' \
  --calib-samples 128 \
  --calib-seqlen 2048 \
  --w-bits 4 \
  --w-group-size 128 \
  --batch-size 1 \
  --search-scale False \
  --work-dir $WORK_DIR