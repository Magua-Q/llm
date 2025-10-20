from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os
import logging
from typing import List, Dict, Optional, Generator  # 新增Generator类型

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class LocalLLM:
    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = os.path.abspath(model_path)
        self.device = device
        self.model = None
        self.tokenizer = None

        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(f"模型路径不存在：{self.model_path}")

        self._load_model()

    def _load_model(self):
        try:
            logger.info(f"开始加载模型：{self.model_path}")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                padding_side="left",
                local_files_only=True
            )
            self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                device_map=self.device,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                local_files_only=True
            )
            self.model.eval()
            logger.info("模型加载完成")

        except Exception as e:
            logger.error(f"模型加载失败：{str(e)}", exc_info=True)
            raise

    # 核心修改：返回生成器（Generator），逐token输出
    def generate_stream(self, messages: List[Dict[str, str]], max_new_tokens: int = 300, temperature: float = 0.7) -> \
    Generator[str, None, None]:
        """流式生成回复（逐token返回）"""
        if not self.model or not self.tokenizer:
            raise RuntimeError("模型未初始化")

        # 构建输入
        input_text = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False
        )

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            return_attention_mask=True,
            padding=True
        ).to(self.device)

        # 记录已生成的token（用于累加解码）
        generated_tokens = []

        # 启用流式生成（每次生成1个token）
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                # 每次生成1个token
                outputs = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=1,  # 关键：每次只生成1个token
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=False
                )

                # 获取新生成的token
                new_token = outputs.sequences[0, -1].item()
                generated_tokens.append(new_token)

                # 如果生成了结束token，停止
                if new_token == self.tokenizer.eos_token_id:
                    break

                # 解码当前累积的token（获取新增的文本）
                current_text = self.tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                )

                # 只返回新增的部分（对比上一次的文本）
                if hasattr(self, '_last_text'):
                    delta = current_text[len(self._last_text):]
                    if delta:
                        yield delta  # 输出新增的字符
                else:
                    # 第一次生成，直接返回当前文本
                    yield current_text

                # 更新最后一次的文本
                self._last_text = current_text

                # 更新输入（将新生成的token加入，继续生成）
                inputs["input_ids"] = outputs.sequences
                inputs["attention_mask"] = torch.cat([
                    inputs["attention_mask"],
                    torch.ones((1, 1), device=self.device, dtype=torch.long)
                ], dim=1)

        # 清除临时变量
        if hasattr(self, '_last_text'):
            delattr(self, '_last_text')


# 单例实例
llm_instance: Optional[LocalLLM] = None


def get_llm(model_path: str, device: str = "cpu") -> LocalLLM:
    global llm_instance
    if llm_instance is None:
        llm_instance = LocalLLM(model_path, device)
    return llm_instance