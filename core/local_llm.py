"""
本地LLM支持模块：支持本地部署的小模型
支持模型：Qwen、ChatGLM、Llama等通过transformers加载的模型
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from . import config


class LocalLLMClient:
    """
    本地LLM客户端，支持通过transformers加载的模型
    """
    
    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        max_length: int = 2048,
        temperature: float = 0.7,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        """
        初始化本地LLM
        
        Args:
            model_name: 模型名称或路径
            device: 设备（cuda/cpu）
            max_length: 最大生成长度
            temperature: 温度参数
            load_in_8bit: 是否使用8bit量化
            load_in_4bit: 是否使用4bit量化
        """
        self.model_name = model_name or config.LOCAL_LLM_MODEL or "Qwen/Qwen2-0.5B-Instruct"
        self.device = device or config.DEVICE
        self.max_length = max_length
        self.temperature = temperature
        
        print(f"正在加载本地模型: {self.model_name}")
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        
        # 设置pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载模型
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
        }
        
        if load_in_8bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif load_in_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto" if self.device == "cuda" else None,
            **model_kwargs,
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        
        print(f"✓ 本地模型加载完成: {self.model_name}")
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        统一的对话接口
        
        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}, ...]
            temperature: 温度参数
            max_tokens: 最大生成token数
            **kwargs: 其他参数
            
        Returns:
            包含content和raw的字典
        """
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens or kwargs.get("max_length", self.max_length)
        
        # 构建prompt
        prompt = self._build_prompt(messages)
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.device)
        
        # 生成配置
        generation_config = GenerationConfig(
            temperature=temperature,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
                **kwargs,
            )
        
        # 解码
        generated_text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        
        return {
            "content": generated_text.strip(),
            "raw": outputs,
        }
    
    def _build_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        构建prompt，支持不同模型的格式
        
        Args:
            messages: 消息列表
            
        Returns:
            格式化后的prompt
        """
        # 检测模型类型
        model_lower = self.model_name.lower()
        
        if "qwen" in model_lower:
            return self._build_qwen_prompt(messages)
        elif "chatglm" in model_lower:
            return self._build_chatglm_prompt(messages)
        elif "llama" in model_lower or "mistral" in model_lower:
            return self._build_llama_prompt(messages)
        else:
            # 默认格式
            return self._build_default_prompt(messages)
    
    def _build_qwen_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Qwen格式的prompt"""
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"
        return prompt
    
    def _build_chatglm_prompt(self, messages: List[Dict[str, str]]) -> str:
        """ChatGLM格式的prompt"""
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"[Round 0]\n\n问：{content}\n\n答："
            elif role == "user":
                prompt += f"[Round {len([m for m in messages if m['role'] == 'user'])}]\n\n问：{content}\n\n答："
        return prompt
    
    def _build_llama_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Llama格式的prompt"""
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"<s>[INST] <<SYS>>\n{content}\n<</SYS>>\n\n"
            elif role == "user":
                prompt += f"{content} [/INST] "
            elif role == "assistant":
                prompt += f"{content} </s>"
        return prompt
    
    def _build_default_prompt(self, messages: List[Dict[str, str]]) -> str:
        """默认格式的prompt"""
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"System: {content}\n\n"
            elif role == "user":
                prompt += f"User: {content}\n\nAssistant: "
            elif role == "assistant":
                prompt += f"{content}\n\n"
        return prompt


if __name__ == "__main__":
    # 测试代码
    print("测试本地LLM...")
    
    try:
        client = LocalLLMClient(
            model_name="Qwen/Qwen2-0.5B-Instruct",
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        
        messages = [
            {"role": "system", "content": "你是一个有用的助手。"},
            {"role": "user", "content": "什么是机器学习？"},
        ]
        
        response = client.chat(messages, max_tokens=200)
        print(f"回答: {response['content']}")
    except Exception as e:
        print(f"测试失败: {e}")
        print("请确保已安装transformers和torch，并且有足够的GPU内存")

