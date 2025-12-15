"""
统一的LLM客户端封装，支持OpenAI、Anthropic以及自定义OpenAI兼容API
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from openai import OpenAI
from anthropic import Anthropic

from . import config

# 延迟导入本地LLM，避免在没有GPU时出错
try:
    from .local_llm import LocalLLMClient
    HAS_LOCAL_LLM = True
except ImportError:
    HAS_LOCAL_LLM = False
    LocalLLMClient = None

# 延迟导入Gemini，避免在没有安装时出错
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    genai = None


LLMProvider = Literal["openai", "anthropic", "custom", "local", "gemini"]


@dataclass
class LLMSettings:
    """LLM调用配置"""

    provider: LLMProvider = "openai"
    model: str = config.QA_LLM
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    max_tokens: int = config.MAX_TOKENS
    temperature: float = 0.7


class LLMClient:
    """
    一个轻量的LLM客户端包装，屏蔽不同厂商之间的差异
    """

    def __init__(self, settings: Optional[LLMSettings] = None):
        self.settings = settings or self._default_settings()
        self.provider = self.settings.provider
        self.model = self.settings.model
        self.max_tokens = self.settings.max_tokens
        self.temperature = self.settings.temperature

        if self.provider == "openai":
            api_key = self.settings.api_key or config.OPENAI_API_KEY
            if not api_key:
                raise ValueError("缺少OPENAI_API_KEY，无法初始化OpenAI客户端")
            self.client = OpenAI(api_key=api_key)
        elif self.provider == "anthropic":
            api_key = self.settings.api_key or config.ANTHROPIC_API_KEY
            if not api_key:
                raise ValueError("缺少ANTHROPIC_API_KEY，无法初始化Anthropic客户端")
            self.client = Anthropic(api_key=api_key)
        elif self.provider == "custom":
            api_key = self.settings.api_key or config.CUSTOM_LLM_API_KEY
            if not api_key:
                raise ValueError("缺少CUSTOM_LLM_API_KEY，无法初始化自定义LLM客户端")
            base_url = self.settings.api_base or config.CUSTOM_LLM_API_BASE
            if not base_url:
                raise ValueError("缺少CUSTOM_LLM_API_BASE，无法初始化自定义LLM客户端")
            self.client = OpenAI(api_key=api_key, base_url=base_url.rstrip("/"))
        elif self.provider == "local":
            if not HAS_LOCAL_LLM:
                raise ValueError("本地LLM模块未安装，请安装transformers和torch")
            model_name = self.settings.model or config.LOCAL_LLM_MODEL
            self.client = LocalLLMClient(
                model_name=model_name,
                device=config.DEVICE,
                load_in_8bit=config.LOCAL_LLM_LOAD_IN_8BIT,
                load_in_4bit=config.LOCAL_LLM_LOAD_IN_4BIT,
            )
        elif self.provider == "gemini":
            if not HAS_GEMINI:
                raise ValueError("Gemini模块未安装，请安装google-generativeai")
            api_key = self.settings.api_key or config.GEMINI_API_KEY
            if not api_key:
                raise ValueError("缺少GEMINI_API_KEY，无法初始化Gemini客户端")
            genai.configure(api_key=api_key)
            self.client = genai
        else:
            raise ValueError(f"未知的LLM提供商: {self.provider}")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        统一的对话接口，返回原始响应字典，调用方自行解析
        """
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens if max_tokens is not None else self.max_tokens

        if self.provider == "local":
            # 本地LLM直接使用chat方法
            return self.client.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        
        if self.provider in {"openai", "custom"}:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            return {
                "content": response.choices[0].message.content.strip(),
                "raw": response,
            }

        if self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs,
            )
            return {
                "content": response.content[0].text.strip(),
                "raw": response,
            }

        if self.provider == "gemini":
            # Gemini API 需要转换消息格式
            model = self.client.GenerativeModel(self.model)
            
            # 提取 system 和 user 消息
            system_prompt = ""
            user_prompt = ""
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    system_prompt = content
                elif role == "user":
                    user_prompt = content
            
            # 合并 system 和 user 消息（Gemini 没有 system 角色）
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{user_prompt}"
            else:
                full_prompt = user_prompt
            
            # 构建生成配置
            generation_config = {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            }
            
            # 调用 Gemini API
            response = model.generate_content(
                full_prompt,
                generation_config=generation_config
            )
            
            return {
                "content": response.text.strip(),
                "raw": response,
            }

        raise ValueError(f"未实现的provider: {self.provider}")

    @staticmethod
    def _default_settings() -> LLMSettings:
        # 优先使用本地LLM（如果启用）
        if config.USE_LOCAL_LLM:
            return LLMSettings(
                provider="local",
                model=config.LOCAL_LLM_MODEL,
                api_key=None,
                api_base=None,
            )
        
        provider = config.LLM_PROVIDER
        if provider == "custom":
            model = config.CUSTOM_QA_MODEL or config.QA_LLM
            api_key = config.CUSTOM_LLM_API_KEY
            api_base = config.CUSTOM_LLM_API_BASE
        elif provider == "anthropic":
            model = config.QA_LLM
            api_key = config.ANTHROPIC_API_KEY
            api_base = None
        elif provider == "gemini":
            model = config.QA_LLM
            api_key = config.GEMINI_API_KEY
            api_base = None
        else:
            model = config.QA_LLM
            api_key = config.OPENAI_API_KEY
            api_base = None

        return LLMSettings(
            provider=provider, model=model, api_key=api_key, api_base=api_base
        )


