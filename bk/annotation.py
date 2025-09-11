from bp_vqa_infer.qwen_2_5_vl_vqa_infer import Qwen2_5_VL_VQAInfer
from PIL import Image

vqa_infer = Qwen2_5_VL_VQAInfer(processor_pretrained_model_name_or_path="Qwen/Qwen2.5-VL-7B-Instruct",
                                pretrained_model_name_or_path="Qwen/Qwen2.5-VL-7B-Instruct")

target_image = Image.open("output/241210_倉庫棟_ 基礎伏図_it/0.png")

# Few-shot prompt for bounding box extraction
human_prompt = """QwenVL HTML """
system_prompt = """You are an AI specialized in recognizing and extracting text from images. Your mission is to analyze the image document and generate the result in QwenVL Document Parser HTML format using specified tags while maintaining user privacy and data integrity."""
qwen_vqa_result, input_size_list = vqa_infer.infer(human_prompt=human_prompt,
                                                        pil_image_list=[target_image],
                                                   system_prompt=system_prompt,
                                                        structured_output=None)
print(qwen_vqa_result)