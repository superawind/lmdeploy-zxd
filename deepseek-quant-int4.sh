# export HF_MODEL=/workspace/data/model/deepseek/deepseek-moe-16b-base-v2
# export WORK_DIR=deepseek/deepseek-moe-16b-base-v2-int4

# export HF_MODEL=/workspace/data/model/qwen/Qwen1.5-7B
# export WORK_DIR=deepseek/qwen-int4

# 不知什么原因会变得特别慢，下面的量化代码
# lmdeploy lite auto_awq \
#    $HF_MODEL \
#   --calib-dataset 'wikitext2' \
#   --calib-samples 128 \
#   --calib-seqlen 2048 \
#   --w-bits 4 \
#   --w-group-size 128 \
#   --batch-size 1 \
#   --search-scale False \
#   --work-dir $WORK_DIR


lmdeploy lite auto_awq \
   /workspace/data/model/qwen/Qwen1.5-7B \
  --calib-dataset 'wikitext2' \
  --calib-samples 128 \
  --calib-seqlen 1024 \
  --w-bits 4 \
  --w-group-size 128 \
  --work-dir ./quant-int4 
#   --search-scale False  # 加该参数后会变得很慢
