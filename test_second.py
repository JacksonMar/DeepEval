import os

import deepeval
import pytest

from deepeval.evaluate import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import AnthropicModel
from deepeval.test_case import LLMTestCase
from langchain_ollama import ChatOllama

from OllamaModelNoThinking import OllamaModelNoThinking

"""

1. На iMac запустіть сервер зі змінною:                                                                                                                                                                                                          
  OLLAMA_HOST=0.0.0.0:11434 ollama serve
  
2. На вашому Mac перевірте з'єднання:                                                                                                                                                                                                            
  curl http://192.168.178.174:11434/api/tags 
  
deepeval set-ollama --model gemma3 --base-url "http://192.168.178.105:11434"
deepeval unset-ollama

deepeval test run test_second.py
"""

# То чим ми тестуємо
judge = OllamaModelNoThinking(
    model=os.getenv("OLLAMA_MODEL_NAME"),
    base_url=os.getenv("LOCAL_MODEL_BASE_URL"),
    temperature=1.0
)

# То чим ми тестуємо
judge_claude = AnthropicModel(
    model="claude-haiku-5-5",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    cost_per_input_token=0.10 / 1_000_000,
    cost_per_output_token=0.50 / 1_000_000,
)


# То шо ми тестуємо
llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL_NAME"),
    base_url=os.getenv("LOCAL_MODEL_BASE_URL"),
    temperature=1.0, # 0.7
    reasoning=False
)

# Hyperparameters збережуться у файлі .deepeval/.latest_test_run.json разом з результатами.
@deepeval.log_hyperparameters
def hyperparameters():
    return {
        "app_model": os.getenv("OLLAMA_MODEL_NAME"),
        "app_temperature": 1.0,
        "app_reasoning": "off",
        "judge_model": os.getenv("LOCAL_MODEL_BASE_URL"),
    }


model = OllamaModelNoThinking( #OllamaModelNoThinking(
    model=os.getenv("OLLAMA_MODEL_NAME"),
    base_url=os.getenv("LOCAL_MODEL_BASE_URL"),
)

example_test_case = LLMTestCase(
    name="test_second",
    input="What is the capital of France?",
    expectedOutput="The capital of France is Paris.",
    actualOutput="Paris"
)


def test_capital_france_static():

    test_capital_france_static_test_case = LLMTestCase(
        name="first_test",
        input="What is the capital of France?",
        expectedOutput="The capital of France is Paris.",
        actualOutput="Paris"

    )
    assert_test(test_capital_france_static_test_case, [AnswerRelevancyMetric(model=judge)])



dataset = EvaluationDataset()
dataset.add_goldens_from_json_file(file_path="goldens.json")

@pytest.mark.parametrize("golden", dataset.goldens, ids=lambda g: g.name)
def test_llm(golden: Golden):
    actual_output = llm.invoke(golden.input).content

    test_llm_test_case = LLMTestCase(
        input=golden.input,
        actualOutput=actual_output,
        expectedOutput=golden.expected_output,
        context=golden.context,
    )
    assert_test(test_llm_test_case, [AnswerRelevancyMetric(model=judge)])

