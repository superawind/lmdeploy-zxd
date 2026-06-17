
# import lmdeploy

# # # 推理方式1:
# # # pipe = lmdeploy.pipeline("/workspace/data/model/deepseek/deepseek-moe-16b-base-v2")
# # pipe = lmdeploy.pipeline("/code/zhaoxudong03/lmdeploy-zxd/qwen_moe_awq_int4")
# pipe = lmdeploy.pipeline("/workspace/qwen_moe_4x7")
# # pipe = lmdeploy.pipeline("/code/zhaoxudong03/lmdeploy-zxd/quant-int4")
# response = pipe(["Hi, pls intro yourself"])

# for res in response:
#     print(res.text)
#     print('\n\n\n')



# # 推理方式2:   就是本质上的推理方式1

# from lmdeploy import turbomind as tm

# load model
# model_path = "/code/zhaoxudong03/lmdeploy-zxd/Qwen1.5-0.5B-int4"
# model_path = "/code/zhaoxudong03/lmdeploy-zxd/quant-int4"
# tm_model = tm.TurboMind.from_pretrained(model_path) # , model_name='qwen'
# generator = tm_model.create_instance()

# # process query
# query = "你好啊兄弟"
# # prompt = tm_model.model.get_prompt(query)
# input_ids = tm_model.tokenizer.encode(query)

# # inference
# for outputs in generator.stream_infer(
#         session_id=0,
#         input_ids=[input_ids]):
#     print(outputs)

# response = tm_model.tokenizer.decode(outputs.token_ids)
# print(response)



from lmdeploy.pytorch import engine as tm  # pytorch 推理引擎
# load model
model_path = "/code/zhaoxudong03/lmdeploy-zxd/Qwen1.5-0.5B-int4"
# model_path = "/code/zhaoxudong03/lmdeploy-zxd/quant-int4"
tm_model = tm.Engine(model_path)
generator = tm_model.create_instance()

# # process query
query = "你好啊兄弟"
try:    
    prompt = tm_model.model.get_prompt(query)
input_ids = tm_model.tokenizer.encode(query)

# # inference
# for outputs in generator.stream_infer(
#         session_id=0,
#         input_ids=[input_ids]):
#     print(outputs)

# response = tm_model.tokenizer.decode(outputs.token_ids)
# print(response)




