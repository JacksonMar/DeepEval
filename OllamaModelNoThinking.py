from typing import Optional, Tuple, Union

from pydantic import BaseModel

from deepeval.models import OllamaModel
from deepeval.models.llms.ollama_model import retry_ollama
from deepeval.utils import convert_to_multi_modal_array, check_if_multimodal


class OllamaModelNoThinking(OllamaModel):
    """OllamaModel that always sends `think=False` to Ollama."""

    def _messages(self, prompt):
        if check_if_multimodal(prompt):
            return self.generate_messages(convert_to_multi_modal_array(prompt))
        return [{"role": "user", "content": prompt}]

    @staticmethod
    def _parse(response, schema):
        content = response.message.content
        return (schema.model_validate_json(content) if schema else content), 0

    @retry_ollama
    def generate(
        self, prompt: str, schema: Optional[BaseModel] = None
    ) -> Tuple[Union[str, BaseModel], float]:
        response = self.load_model().chat(
            model=self.name,
            messages=self._messages(prompt),
            format=schema.model_json_schema() if schema else None,
            options={"temperature": self.temperature, **self.generation_kwargs},
            think=False,
        )
        return self._parse(response, schema)

    @retry_ollama
    async def a_generate(
        self, prompt: str, schema: Optional[BaseModel] = None
    ) -> Tuple[Union[str, BaseModel], float]:
        response = await self.load_model(async_mode=True).chat(
            model=self.name,
            messages=self._messages(prompt),
            format=schema.model_json_schema() if schema else None,
            options={"temperature": self.temperature, **self.generation_kwargs},
            think=False,
        )
        return self._parse(response, schema)
