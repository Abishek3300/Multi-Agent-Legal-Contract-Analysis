import os
from config.settings import settings
from strands.models.openai import OpenAIModel
from typing import Any, TypeVar, AsyncGenerator
from pydantic import BaseModel
from strands.types.content import Messages, SystemContentBlock
from strands.types.tools import ToolSpec, ToolChoice
from strands.types.streaming import StreamEvent
import openai
import json

T = TypeVar("T", bound=BaseModel)

class CustomOpenAIModel(OpenAIModel):
    def format_request(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        tool_choice: ToolChoice | None = None,
        *,
        system_prompt_content: list[SystemContentBlock] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Call superclass format_request to build the base request parameters dictionary
        req = super().format_request(
            messages,
            tool_specs,
            system_prompt,
            tool_choice,
            system_prompt_content=system_prompt_content,
            **kwargs
        )
        
        # Pull custom parameters (like provider routing settings for OpenRouter)
        # into extra_body instead of top-level keyword arguments, preventing TypeErrors from the OpenAI SDK.
        params = self.config.get("params") or {}
        if params:
            for k in list(params.keys()):
                req.pop(k, None)
            req["extra_body"] = params
            
        return req

    async def structured_output(
        self, output_model: type[T], prompt: Messages, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        """Get structured output from the model, using standard JSON mode to support all providers."""
        async with self._get_client() as client:
            extra_body = self.config.get("params", {})
            try:
                # Format request messages
                req = self.format_request(prompt, system_prompt=system_prompt)
                request_messages = req["messages"]
                
                # Append JSON schema instructions to guide the model
                schema_json = json.dumps(output_model.model_json_schema())
                instructions = f"\n\nIMPORTANT: You must respond with a JSON object matching this schema:\n{schema_json}"
                
                if request_messages:
                    last_msg = request_messages[-1]
                    if last_msg.get("role") == "user":
                        content = last_msg.get("content")
                        if isinstance(content, list):
                            # Append to the first text block or add a new one
                            for block in content:
                                if isinstance(block, dict) and block.get("type") == "text":
                                    block["text"] = block.get("text", "") + instructions
                                    break
                            else:
                                content.append({"type": "text", "text": instructions})
                        elif isinstance(content, str):
                            last_msg["content"] = content + instructions
                
                # Use standard completion with JSON mode
                response = await client.chat.completions.create(
                    model=self.get_config()["model_id"],
                    messages=request_messages,
                    response_format={"type": "json_object"},
                    extra_body=extra_body,
                )
            except openai.BadRequestError as e:
                if hasattr(e, "code") and e.code == "context_length_exceeded":
                    from strands.types.exceptions import ContextWindowOverflowException
                    raise ContextWindowOverflowException(str(e)) from e
                raise
            except openai.RateLimitError as e:
                from strands.types.exceptions import ModelThrottledException
                raise ModelThrottledException(str(e)) from e
            except openai.APIError as e:
                error_message = str(e)
                _CONTEXT_OVERFLOW_MESSAGES = [
                    "Input is too long for requested model",
                    "input length and `max_tokens` exceed context limit",
                    "too many total text bytes",
                ]
                if any(overflow_msg in error_message for overflow_msg in _CONTEXT_OVERFLOW_MESSAGES):
                    from strands.types.exceptions import ContextWindowOverflowException
                    raise ContextWindowOverflowException(error_message) from e
                raise

        if len(response.choices) > 1:
            raise ValueError("Multiple choices found in the OpenAI response.")

        choice = response.choices[0]
        content = choice.message.content
        if not content:
            raise ValueError("Empty response received from the model.")
            
        parsed_dict = json.loads(content.strip())
        parsed = output_model.model_validate(parsed_dict)
        yield {"output": parsed}

def get_llm_model():
    """
    Factory function to dynamically instantiate the correct Strands model wrapper.
    Supports both native Google Gemini and custom OpenAI-compatible endpoints (like OpenRouter).
    """
    provider = settings.llm_provider.lower()
    
    if provider == "openai" or settings.llm_base_url:
        api_key = settings.llm_api_key or settings.gemini_api_key
        base_url = settings.llm_base_url or None
        model_id = settings.llm_model_id or "deepseek/deepseek-v4-flash"
        
        print(f"Loading custom OpenAI-compatible client model: {model_id} from {base_url or 'default endpoint'}")
        
        # Configure OpenRouter-specific parameters to force the deepseek provider endpoint
        params = {
            "provider": {
                "order": ["deepseek"],
                "allow_fallbacks": False
            }
        }
        
        # We pass client_args instead of an instantiated sync Client.
        # This allows OpenAIModel's internal async context manager to correctly
        # instantiate AsyncOpenAI inside the event loop for each request.
        client_args = {
            "api_key": api_key,
            "base_url": base_url,
        }
        
        return CustomOpenAIModel(
            model_id=model_id,
            client_args=client_args,
            params=params,
        )
        
    else:
        # Default to native Gemini
        from strands.models.gemini import GeminiModel
        from google.genai import Client
        
        api_key = settings.gemini_api_key
        model_id = settings.gemini_model_id or "gemini-2.5-flash"
        
        print(f"Loading native Gemini client model: {model_id}")
        
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured in config/.env. "
                "Please replace the placeholder with a valid API key."
            )
            
        client = Client(api_key=api_key)
        return GeminiModel(client=client, model_id=model_id)
