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
            # 对于custom provider，不使用OpenAI SDK，而是使用requests直接调用API
            # 这样可以避免OpenAI SDK的base_url处理问题，与enhance_mineru_output.py保持一致
            # 存储API配置，供chat方法使用
            self.api_key = api_key
            # 确保base_url格式正确：统一处理逻辑
            base_url = base_url.rstrip("/")
            # 如果base_url是 https://api.gpt.ge，添加 /v1
            if base_url == "https://api.gpt.ge" or base_url.endswith("api.gpt.ge/"):
                base_url = "https://api.gpt.ge/v1"
            # 确保base_url以/v1结尾
            elif not base_url.endswith("/v1"):
                if "api.gpt.ge" in base_url and "/v1" not in base_url:
                    base_url = base_url.rstrip("/") + "/v1"
            self.base_url = base_url
            # 不创建OpenAI客户端，避免SDK的base_url处理问题
            self.client = None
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
        
        if self.provider == "openai":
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
        
        if self.provider == "custom":
            # 对于custom provider，使用requests直接调用API，避免OpenAI SDK的base_url处理问题
            # 这样可以与enhance_mineru_output.py中的方式保持一致
            import requests
            # 使用初始化时存储的API配置
            api_key = getattr(self, 'api_key', None) or self.settings.api_key or config.CUSTOM_LLM_API_KEY
            # 获取base_url，优先使用初始化时存储的值
            stored_base_url = getattr(self, 'base_url', None)
            settings_base_url = self.settings.api_base
            config_base_url = config.CUSTOM_LLM_API_BASE
            base_url = stored_base_url or settings_base_url or config_base_url
            
            # 调试信息：记录所有base_url来源
            if not base_url:
                raise ValueError(
                    f"base_url未设置！\n"
                    f"  stored_base_url: {stored_base_url}\n"
                    f"  settings_base_url: {settings_base_url}\n"
                    f"  config_base_url: {config_base_url}"
                )
            
            # 确保不会使用OpenAI SDK
            if self.client is not None:
                raise RuntimeError("Custom provider不应该有OpenAI客户端，请检查初始化代码")
            
            # 根据API文档：https://api-gpt-ge.apifox.cn/381349186e0
            # 使用Gemini原生格式：/v1beta/models/{model}:generateContent
            # server是 https://api.gpt.ge
            base_url = "https://api.gpt.ge"
            model = self.model
            url = f"{base_url}/v1beta/models/{model}:generateContent"
            
            # 转换OpenAI格式的messages为Gemini原生格式
            # OpenAI格式: [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
            # Gemini格式: {"contents": [{"role": "user", "parts": [{"text": "..."}]}]}
            contents = []
            system_prompt = ""
            
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                
                if role == "system":
                    # Gemini没有system角色，需要合并到第一个user消息中
                    system_prompt = content
                elif role == "user":
                    # 如果有system prompt，合并到user消息中
                    if system_prompt:
                        full_content = f"{system_prompt}\n\n{content}"
                        system_prompt = ""  # 只使用一次
                    else:
                        full_content = content
                    
                    contents.append({
                        "role": "user",
                        "parts": [{"text": full_content}]
                    })
                elif role == "assistant":
                    contents.append({
                        "role": "assistant",
                        "parts": [{"text": content}]
                    })
            
            # 如果还有未使用的system prompt，添加到第一个消息
            if system_prompt and contents:
                if contents[0]["role"] == "user":
                    first_text = contents[0]["parts"][0]["text"]
                    contents[0]["parts"][0]["text"] = f"{system_prompt}\n\n{first_text}"
            
            # 构建Gemini原生格式的请求体
            payload = {
                "contents": contents
            }
            
            # 添加可选参数到generationConfig（根据Gemini API文档）
            generation_config = {}
            if temperature is not None:
                generation_config["temperature"] = temperature
            if max_tokens is not None:
                generation_config["maxOutputTokens"] = max_tokens
            
            # 如果有generationConfig参数，添加到payload
            if generation_config:
                payload["generationConfig"] = generation_config
            
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            try:
                response = requests.post(url, json=payload, headers=headers, timeout=120)
                response.raise_for_status()
                result = response.json()
                
                # 解析Gemini原生格式的响应
                # Gemini原生响应格式：{"candidates": [{"content": {"parts": [{"text": "..."}]}}]}
                content = ""
                if "candidates" in result and len(result["candidates"]) > 0:
                    candidate = result["candidates"][0]
                    if "content" in candidate and "parts" in candidate["content"]:
                        parts = candidate["content"]["parts"]
                        # 合并所有parts中的text内容（可能有多个parts）
                        text_parts = []
                        for part in parts:
                            if "text" in part:
                                text_parts.append(part["text"])
                        if text_parts:
                            content = " ".join(text_parts).strip()
                elif "choices" in result and len(result["choices"]) > 0:
                    # 兼容OpenAI格式的响应
                    content = result["choices"][0].get("message", {}).get("content", "").strip()
                else:
                    # 如果响应格式不同，尝试其他字段
                    content = str(result).strip()
                
                if not content:
                    raise ValueError(f"无法从响应中提取内容。响应格式: {list(result.keys())}")
                
                return {
                    "content": content,
                    "raw": result,
                }
            except Exception as e:
                # 提供更详细的错误信息
                error_msg = f"Custom API调用失败: {e}"
                if hasattr(e, 'response'):
                    if hasattr(e.response, 'url'):
                        error_msg += f"\n请求URL: {e.response.url}"
                    if hasattr(e.response, 'text'):
                        try:
                            error_detail = e.response.json()
                            error_msg += f"\n错误详情: {error_detail}"
                        except:
                            error_msg += f"\n响应内容: {e.response.text[:200]}"
                error_msg += f"\n构建的URL: {url}"
                error_msg += f"\n模型: {model}"
                raise RuntimeError(error_msg) from e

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


