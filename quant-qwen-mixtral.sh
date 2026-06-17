## 通过debug方式分析 lmdeploy代码，添加moe模型的量化

# export HF_MODEL=/workspace/data/model/qwen/Qwen1.5-0.5B
# export HF_MODEL=/workspace/data/qwen_moe_test/origin_moel/qwen_moe_4x7

### 4bit search_scale = False
# export HF_MODEL=/workspace/qwen_moe_4x7
# export WORK_DIR=qwen_moe_awq_int4_last

# lmdeploy lite auto_awq \
#    $HF_MODEL \
#   --calib-dataset 'wikitext2' \
#   --calib-samples 128 \
#   --calib-seqlen 2048 \
#   --w-bits 4 \
#   --w-group-size 128 \
#   --batch-size 1 \
#   --work-dir $WORK_DIR

export HF_MODEL=/workspace/qwen_moe_4x7
export WORK_DIR=qwen_moe_awq_int4_search_scales

lmdeploy lite auto_awq \
   $HF_MODEL \
  --calib-dataset 'wikitext2' \
  --calib-samples 128 \
  --calib-seqlen 2048 \
  --w-bits 4 \
  --w-group-size 128 \
  --batch-size 1 \
  --search-scale True \
  --work-dir $WORK_DIR

