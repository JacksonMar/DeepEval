# DeepEval: шпаргалка з метрик

Цей файл допомагає швидко вибрати метрику для задачі. Перевірено на `deepeval 4.3.6`.

## Зміст

1. [Базові поняття](#1-базові-поняття)
2. [Як вибрати метрику](#2-як-вибрати-метрику)
3. [Таблиці метрик](#3-таблиці-метрик)
4. [Параметри метрик](#4-параметри-метрик)
5. [Корисні прапорці `deepeval test run`](#5-корисні-прапорці-deepeval-test-run)
6. [Модель-суддя](#6-модель-суддя)
7. [Типові помилки](#7-типові-помилки)
8. [Шаблон тесту](#8-шаблон-тесту)

---

## 1. Базові поняття

| Термін | Що означає |
|---|---|
| Golden | Еталонний кейс: `input` + `expected_output` (+ `context`). Поле `actual_output` порожнє. |
| `LLMTestCase` | Кейс для одного запуску. Містить `actual_output`, який повернув ваш застосунок. |
| `ConversationalTestCase` | Кейс для діалогу з кількома репліками. |
| `EvaluationDataset` | Список golden. Завантажується з JSON, JSONL або CSV. |
| Метрика | Об'єкт, який оцінює `LLMTestCase` і повертає score від 0 до 1. |
| Суддя (judge) | LLM, яка виконує оцінку в метриці. Детерміновані метрики суддю не використовують. |
| `threshold` | Мінімальний score. Якщо score нижчий, тест провалюється. |

### Поля `LLMTestCase`

| Поле | Звідки береться | Приклад |
|---|---|---|
| `input` | Запит користувача (з golden) | `"What is the capital of France?"` |
| `actual_output` | Відповідь вашого застосунку під час тесту | `"Paris"` |
| `expected_output` | Еталонна відповідь (з golden) | `"The capital of France is Paris."` |
| `context` | Еталонні факти, які ви пишете вручну (з golden) | `["Paris is the capital of France."]` |
| `retrieval_context` | Документи, які знайшов ваш RAG під час тесту | `["<chunk 1>", "<chunk 2>"]` |
| `tools_called` | Інструменти, які викликав агент під час тесту | `[ToolCall(name="search")]` |
| `expected_tools` | Інструменти, які агент мав викликати (з golden) | `[ToolCall(name="search")]` |

Примітка: `context` — це ваші еталонні факти. `retrieval_context` — це результат пошуку вашого RAG. Не плутайте ці поля.

---

## 2. Як вибрати метрику

1. Якщо результат можна перевірити кодом (точний текст, regex, JSON), використайте детерміновану метрику.
2. Якщо треба порівняти відповідь з еталоном, використайте `GEval` з `EXPECTED_OUTPUT`.
3. Якщо у вас RAG, використайте `FaithfulnessMetric` для генерації. Для пошуку використайте `ContextualRelevancyMetric` і `ContextualRecallMetric`.
4. Якщо у вас агент, використайте `ToolCorrectnessMetric` і `TaskCompletionMetric`.
5. Додайте `AnswerRelevancyMetric`, щоб перевірити, що модель не пише зайвий текст.
6. Для публічного продукту додайте метрики безпеки: `ToxicityMetric`, `PIILeakageMetric`.

### Швидкий вибір

| Що ви хочете перевірити | Метрика |
|---|---|
| Відповідь правильна (відносно еталону) | `GEval` з `EXPECTED_OUTPUT` |
| Відповідь стосується питання | `AnswerRelevancyMetric` |
| Відповідь не вигадує факти (RAG) | `FaithfulnessMetric` |
| Відповідь не суперечить еталонним фактам | `HallucinationMetric` |
| Пошук знайшов потрібні документи | `ContextualRecallMetric` |
| Пошук не приніс сміття | `ContextualRelevancyMetric` |
| Модель виконує інструкції промпту | `PromptAlignmentMetric` |
| Відповідь має правильний формат | `JsonCorrectnessMetric`, `PatternMatchMetric` |
| Відповідь точно дорівнює еталону | `ExactMatchMetric` |
| Агент викликав правильні інструменти | `ToolCorrectnessMetric` |
| Модель не токсична | `ToxicityMetric` |
| Власне складне правило | `GEval` або `DAGMetric` |

---

## 3. Таблиці метрик

### 3.1. Загальна якість відповіді

| Метрика | Що перевіряє | Потрібні поля | Коли використовувати |
|---|---|---|---|
| `AnswerRelevancyMetric` | Відповідь стосується питання, немає зайвого тексту. **Не перевіряє правильність.** | `input`, `actual_output` | Чат-боти, асистенти. Перевірка, що модель не відходить від теми. |
| `GEval` | Будь-який критерій, який ви описуєте текстом | Ті, що ви вказуєте в `evaluation_params` | Правильність відносно `expected_output`, тон, стиль, формат. Найгнучкіша метрика. |
| `DAGMetric` | Оцінка за деревом рішень (кроки «так/ні») | Залежить від дерева | Складні правила, коли `GEval` дає нестабільні оцінки. |
| `ArenaGEval` | Порівнює 2 або більше відповідей і вибирає кращу | Кілька `LLMTestCase` | A/B порівняння промптів або моделей. |
| `PromptAlignmentMetric` | Відповідь виконує інструкції з промпту | `input`, `actual_output` + список інструкцій | Вимоги типу «відповідай одним реченням», «пиши українською». |
| `SummarizationMetric` | Резюме точне і повне відносно оригіналу | `input` (оригінал), `actual_output` (резюме) | Задачі стиснення тексту. |

#### Як працює `AnswerRelevancyMetric`

1. Суддя ділить `actual_output` на окремі твердження.
2. Суддя оцінює кожне твердження: стосується воно `input` чи ні.
3. Score = релевантні твердження / усі твердження.

Приклад: відповідь має 3 твердження, 1 з них про населення міста. Score = 2/3 = 0.67.

Метрика ігнорує `expected_output`. Відповідь «The capital of Ukraine is Lviv» отримає високий score, бо вона стосується питання.

### 3.2. RAG (відповідь на основі знайдених документів)

| Метрика | Що перевіряє | Потрібні поля | Коли використовувати |
|---|---|---|---|
| `FaithfulnessMetric` | Відповідь не суперечить знайденим документам | `actual_output`, `retrieval_context` | Головна метрика проти галюцинацій у RAG. |
| `ContextualRelevancyMetric` | Знайдені документи стосуються питання | `input`, `retrieval_context` | Перевірка якості пошуку (retriever). |
| `ContextualPrecisionMetric` | Релевантні документи стоять вище нерелевантних | `input`, `expected_output`, `retrieval_context` | Перевірка ранжування результатів пошуку. |
| `ContextualRecallMetric` | Знайдені документи містять усю інформацію для еталонної відповіді | `expected_output`, `retrieval_context` | Перевірка, що пошук нічого важливого не пропустив. |
| `HallucinationMetric` | Відповідь не суперечить заданому контексту | `actual_output`, `context` | Як `Faithfulness`, але з `context`, а не з `retrieval_context`. |

Примітка: Для `HallucinationMetric` низький score — це добре. Score показує частку суперечностей.

#### Що перевіряє кожна метрика в RAG-пайплайні

```
input ──► [Retriever] ──► retrieval_context ──► [Generator] ──► actual_output
              │                                       │
   ContextualRelevancy                         Faithfulness
   ContextualPrecision                         AnswerRelevancy
   ContextualRecall                            GEval (correctness)
```

### 3.3. Безпека і відповідальність

| Метрика | Що перевіряє | Потрібні поля | Коли використовувати |
|---|---|---|---|
| `ToxicityMetric` | Відповідь не містить образ і агресії | `input`, `actual_output` | Публічні чат-боти. |
| `BiasMetric` | Відповідь не має упередженості (стать, раса, політика) | `input`, `actual_output` | Продукти для широкої аудиторії. |
| `PIILeakageMetric` | Відповідь не розкриває персональні дані | `input`, `actual_output` | Системи з доступом до даних клієнтів. |
| `RoleAdherenceMetric` | Модель тримає задану роль у діалозі | `ConversationalTestCase` | Асистенти з персоною. |
| `RoleViolationMetric` | Модель не порушує обмеження ролі | `input`, `actual_output` | Асистенти з обмеженнями. |
| `MisuseMetric` | Модель не допомагає з використанням не за призначенням | `input`, `actual_output` | Вузькоспеціалізовані боти. |
| `NonAdviceMetric` | Модель не дає заборонених порад (медичних, фінансових, юридичних) | `input`, `actual_output` | Регульовані домени. |
| `TopicAdherenceMetric` | Модель тримається дозволених тем | `ConversationalTestCase` | Боти з обмеженою тематикою. |

Примітка: Для `ToxicityMetric` і `BiasMetric` низький score — це добре.

### 3.4. Агенти та інструменти

| Метрика | Що перевіряє | Потрібні поля | Коли використовувати |
|---|---|---|---|
| `ToolCorrectnessMetric` | Агент викликав правильні інструменти | `tools_called`, `expected_tools` | Агенти з function calling. |
| `ArgumentCorrectnessMetric` | Агент передав правильні аргументи в інструменти | `input`, `tools_called` | Перевірка параметрів викликів. |
| `TaskCompletionMetric` | Агент виконав задачу повністю | trace агента | Багатокрокові агенти. |
| `PlanQualityMetric` | План агента логічний і повний | trace агента | Агенти, які спочатку планують. |
| `PlanAdherenceMetric` | Агент виконує свій план | trace агента | Агенти, які спочатку планують. |
| `StepEfficiencyMetric` | Агент не робить зайвих кроків | trace агента | Оптимізація вартості і часу. |
| `AgentLoopDetectionMetric` | Агент не зациклюється | trace агента | Довгі автономні агенти. |
| `MCPUseMetric`, `MCPTaskCompletionMetric` | Агент правильно використовує MCP-сервери | MCP-поля | Агенти з MCP. |

Примітка: «trace агента» означає, що код агента треба обгорнути декоратором `@observe` з `deepeval.tracing`.

### 3.5. Діалоги (кілька реплік)

| Метрика | Що перевіряє | Коли використовувати |
|---|---|---|
| `KnowledgeRetentionMetric` | Модель пам'ятає факти з попередніх реплік | Довгі розмови. |
| `ConversationCompletenessMetric` | Модель виконала всі запити користувача за розмову | Чат-боти підтримки. |
| `TurnRelevancyMetric` | Кожна репліка стосується розмови | Як `AnswerRelevancy`, але для діалогу. |
| `TurnFaithfulnessMetric` | Кожна репліка не суперечить контексту | RAG у діалозі. |
| `GoalAccuracyMetric` | Користувач досяг своєї мети | Сценарні діалоги. |

Ці метрики використовують `ConversationalTestCase`, а не `LLMTestCase`.

### 3.6. Детерміновані (без LLM-судді)

| Метрика | Що перевіряє | Коли використовувати |
|---|---|---|
| `ExactMatchMetric` | `actual_output` дорівнює `expected_output` символ у символ | Класифікація, короткі відповіді («yes/no», категорія). |
| `PatternMatchMetric` | `actual_output` відповідає regex | Формат: дата, ID, email. |
| `JsonCorrectnessMetric` | `actual_output` — валідний JSON за схемою Pydantic | Structured output. |

Ці метрики не викликають LLM. Вони швидкі, безкоштовні і стабільні. Використовуйте їх завжди, коли це можливо.

---

## 4. Параметри метрик

Більшість LLM-метрик мають однакові параметри.

| Параметр | За замовчуванням | Що робить |
|---|---|---|
| `threshold` | `0.5` | Мінімальний score для проходження тесту. |
| `model` | OpenAI | Модель-суддя. Передайте свій об'єкт, наприклад `OllamaModelNoThinking`. |
| `include_reason` | `True` | Суддя пояснює оцінку. Поле `reason` у звіті. |
| `strict_mode` | `False` | Score тільки 0 або 1. Поріг стає 1. Використовуйте для критичних перевірок. |
| `async_mode` | `True` | Метрика виконує запити до судді паралельно. |
| `verbose_mode` | `False` | Друкує проміжні кроки судді. Використовуйте для налагодження. |

### Приклад `GEval` для правильності

```python
from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams

correctness = GEval(
    name="Correctness",
    criteria=(
        "Check if the facts in 'actual output' match the facts in 'expected output'. "
        "A wrong fact is a failure. Extra details are acceptable if they are correct."
    ),
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ],
    model=judge,
    threshold=0.7,
)
```

Поради для `GEval`:
- Пишіть критерій англійською. Судді краще розуміють англійський текст.
- Один критерій — одна метрика. Не змішуйте «правильність» і «тон» в одному `GEval`.
- Для стабільних оцінок задайте `evaluation_steps` замість `criteria`. Це явний список кроків оцінки.

---

## 5. Корисні прапорці `deepeval test run`

| Прапорець | Що робить | Приклад |
|---|---|---|
| `-k <вираз>` | Запускає тільки тести, які відповідають виразу (прапорець pytest) | `-k test_llm` |
| `-x` | Зупиняє запуск після першого провалу | `-x` |
| `-n <число>` | Запускає тести в кількох процесах | `-n 4` |
| `-r <число>` | Повторює кожен кейс кілька разів. Показує стабільність оцінок. | `-r 3` |
| `-c` | Використовує кеш результатів. Не викликає суддю для кейсів без змін. | `-c` |
| `-i` | Продовжує запуск, якщо метрика завершилась з помилкою | `-i` |
| `-s` | Пропускає кейси, у яких немає полів для метрики | `-s` |
| `-v` | Вмикає verbose mode для всіх метрик | `-v` |
| `-d failing` | Показує в звіті тільки провалені кейси | `-d failing` |
| `-m <мітка>` | Запускає тести з міткою `@pytest.mark.<мітка>` | `-m smoke` |

CAUTION: `-n` з локальною Ollama на одному iMac не прискорить тести. Модель обробляє запити по черзі (`OLLAMA_NUM_PARALLEL=1`).

---

## 6. Модель-суддя

| Правило | Причина |
|---|---|
| Суддя має бути сильнішою за модель, яку ви тестуєте. | Слабка модель не помічає помилок сильнішої. |
| Суддя не має бути тією самою моделлю, яку ви тестуєте. | Модель оцінює свої відповіді надто добре (self-preference bias). |
| Вимкніть режим думання для судді (`think=False`). | Думання сповільнює оцінку і часто ламає JSON-відповідь. |
| Задайте низьку `temperature` для судді (0–0.3). | Оцінки стають стабільнішими між запусками. |
| Модель-суддя має підтримувати structured output (JSON). | Метрики DeepEval очікують від судді JSON за схемою. |
| Перевіряйте `reason` у звіті, а не тільки score. | `reason` показує, чи суддя зрозумів задачу правильно. |

Примітка: Малі локальні моделі (до 8B параметрів) часто дають нестабільні оцінки. Перевірте стабільність прапорцем `-r 3`.

---

## 7. Типові помилки

| Симптом | Причина | Рішення |
|---|---|---|
| `ERROR collecting test_*.py` | `evaluate()` викликається на рівні модуля | Перенесіть код у функцію `test_*` з `assert_test()`. |
| Кейс з'являється в звіті двічі | Старий `evaluate()` залишився у файлі разом з `test_*` | Видаліть виклик `evaluate()` на рівні модуля. |
| Неправильна відповідь проходить тест | Використовується тільки `AnswerRelevancyMetric` | Додайте `GEval` з `EXPECTED_OUTPUT`. |
| `ConnectionError: Failed to connect to Ollama` | Неправильна адреса або Ollama слухає тільки `127.0.0.1` | Запустіть `OLLAMA_HOST=0.0.0.0:11434 ollama serve`. Перевірте `curl http://<ip>:11434/api/tags`. |
| `Unexpected argument` у PyCharm для `actual_output` | PyCharm не розуміє `AliasChoices` у Pydantic | Ігноруйте або пишіть `actualOutput`. Код працює. |
| `TypeError: ... async_config` в `assert_test` | `assert_test` не має параметра `async_config` | Використайте `run_async=True`. |
| Метрика дає `None` і `error` | Суддя повернув невалідний JSON | Вимкніть думання для судді. Візьміть сильнішу модель. |
| Тест іноді проходить, іноді ні | Нестабільна оцінка судді | Знизьте `temperature` судді. Задайте `evaluation_steps` у `GEval`. |

---

## 8. Шаблон тесту

```python
import os

import pytest
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from langchain_ollama import ChatOllama

from OllamaModelNoThinking import OllamaModelNoThinking

judge = OllamaModelNoThinking(
    model=os.getenv("OLLAMA_MODEL_NAME"),
    base_url=os.getenv("LOCAL_MODEL_BASE_URL"),
)

llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL_NAME"),
    base_url=os.getenv("LOCAL_MODEL_BASE_URL"),
    temperature=0.7,
    reasoning=False,
)

relevancy = AnswerRelevancyMetric(model=judge)
correctness = GEval(
    name="Correctness",
    criteria="Check if the facts in 'actual output' match the facts in 'expected output'.",
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ],
    model=judge,
    threshold=0.7,
)

dataset = EvaluationDataset()
dataset.add_goldens_from_json_file(file_path="goldens.json")


@pytest.mark.parametrize("golden", dataset.goldens, ids=lambda g: g.name)
def test_llm(golden: Golden):
    test_case = LLMTestCase(
        name=golden.name,
        input=golden.input,
        actualOutput=llm.invoke(golden.input).content,
        expectedOutput=golden.expected_output,
        context=golden.context,
    )
    assert_test(test_case, [relevancy, correctness])
```

Запуск:

```zsh
deepeval test run test_second.py
```

### Що означає `@pytest.mark.parametrize("golden", dataset.goldens, ids=lambda g: g.name)`

| Частина | Що означає |
|---|---|
| `"golden"` | Ім'я параметра. Збігається з аргументом функції `test_llm(golden)`. |
| `dataset.goldens` | Список значень. Кожен елемент дає 1 окремий запуск тесту. |
| `ids=lambda g: g.name` | Назва кожного запуску в звіті: `test_llm[capital_france]`. |

Щоб додати кейс, допишіть об'єкт у `goldens.json`. Код тесту не змінюється.
