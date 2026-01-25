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
            # 使用 OpenAI 兼容的 /chat/completions，与 generate_ground_truth、使用文档一致。
            # CUSTOM_LLM_API_BASE 应为 https://api.gpt.ge/v1 等，不再走 Gemini 原生 generateContent。
            import requests

            api_key = getattr(self, 'api_key', None) or self.settings.api_key or config.CUSTOM_LLM_API_KEY
            stored_base_url = getattr(self, 'base_url', None)
            settings_base_url = self.settings.api_base
            config_base_url = config.CUSTOM_LLM_API_BASE
            base_url = (stored_base_url or settings_base_url or config_base_url or "").rstrip("/")

            if not base_url:
                raise ValueError(
                    f"base_url 未设置 (CUSTOM_LLM_API_BASE)。"
                )

            if self.client is not None:
                raise RuntimeError("Custom provider 不应初始化 OpenAI 客户端")

            url = f"{base_url}/chat/completions"
            payload = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

            try:
                response = requests.post(url, json=payload, headers=headers, timeout=120)
                response.raise_for_status()
                result = response.json()

                def _extract_text_from_message(msg) -> str:
                    if msg is None:
                        return ""
                    if isinstance(msg, str):
                        return msg.strip()
                    if not isinstance(msg, dict):
                        return ""
                    raw = msg.get("content")
                    if isinstance(raw, str):
                        return raw.strip()
                    # 部分 OpenAI 兼容 / 多模态接口：content 为 [{"type":"text","text":"..."}]
                    if isinstance(raw, list):
                        out = []
                        for p in raw:
                            if isinstance(p, dict) and (p.get("type") == "text" or "text" in p):
                                t = p.get("text")
                                if isinstance(t, str) and t.strip():
                                    out.append(t.strip())
                        return " ".join(out) if out else ""

                content = ""
                c0 = None

                # 1) OpenAI 格式：choices[0].message.content（支持 content 为 str 或 list）
                if "choices" in result and len(result["choices"]) > 0:
                    c0 = result["choices"][0]
                    msg = c0.get("message")
                    content = _extract_text_from_message(msg if isinstance(msg, dict) else {})
                    # 少数兼容实现把内容放在 choices[0].delta 里（即便未开 streaming）
                    if not content:
                        content = _extract_text_from_message(c0.get("delta") if isinstance(c0.get("delta"), dict) else {})

                # 2) 若没有 choices，尝试 Gemini 原生格式（部分代理可能混用）
                if not content and "candidates" in result and len(result["candidates"]) > 0:
                    c = result["candidates"][0]
                    parts = (c.get("content") or {}).get("parts") or []
                    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
                    if texts:
                        content = " ".join(texts).strip()
                    reason = c.get("finishReason") or c.get("finish_reason")
                    if not content and reason:
                        raise ValueError(
                            f"模型返回无文本内容，finishReason={reason}。"
                            f" 若为 SAFETY/BLOCKED，请调整请求或更换模型。响应键: {list(result.keys())}"
                        )

                # 3) 仍为空时：给出诊断信息，便于排查
                if not content:
                    reason = (c0 or {}).get("finish_reason") or (c0 or {}).get("finishReason")
                    if reason == "content_filter":
                        raise ValueError(
                            f"接口返回 content_filter，模型未生成内容（可能触发安全策略）。响应键: {list(result.keys())}"
                        )
                    # finish_reason=length 表示因 max_tokens 被截断；部分代理在截断时可能返回空 content
                    if reason == "length":
                        raise ValueError(
                            f"输出因达到 max_tokens 限制被截断，且未返回任何文本（content 为空）。"
                            f"请尝试：1) 增大 MAX_TOKENS（当前: {max_tokens}，可在 .env 中设置 MAX_TOKENS=4096 等）；"
                            f"2) 缩短输入的上下文或 prompt。请求: {url}，模型: {self.model}"
                        )
                    diag = []
                    if c0 is not None:
                        diag.append(f"choices[0] 的键: {list(c0.keys())}")
                        diag.append(f"finish_reason: {repr((c0 or {}).get('finish_reason'))}")
                        m = c0.get("message")
                        if m is not None:
                            diag.append(f"message 的键: {list(m.keys()) if isinstance(m, dict) else type(m).__name__}")
                            if isinstance(m, dict):
                                dc = m.get("content")
                                diag.append(f"content 类型: {type(dc).__name__}, 示例: {repr(str(dc)[:200]) if dc is not None else 'None'}")
                    raise ValueError(
                        f"无法从响应中提取内容。响应键: {list(result.keys())}；"
                        f"请确认该地址为 OpenAI 兼容 /chat/completions：{url}。"
                        f" 诊断: {'; '.join(diag) if diag else '无'}"
                    )

                return {"content": content, "raw": result}
            except Exception as e:
                err = f"Custom API 调用失败: {e}\n请求: {url}\n模型: {self.model}"
                if hasattr(e, "response") and e.response is not None:
                    if getattr(e.response, "url", None):
                        err += f"\n响应 URL: {e.response.url}"
                    if getattr(e.response, "text", None):
                        try:
                            err += f"\n响应 body: {e.response.json()}"
                        except Exception:
                            err += f"\n响应 body: {e.response.text[:500]}"
                raise RuntimeError(err) from e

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


