
import json
import urllib.request
import urllib.error

MODEL_NAME = "qwen2.5:1.5b"
OLLAMA_URL = "http://localhost:11434/api/generate"


def generate_answer(query, results):
    if not results:
        return "В документах нет информации для ответа на этот вопрос."

    context = "\n\n".join(
        f"Документ: {metadata['source']}\n{text}"
        for text, metadata in results
    )

    prompt = f"""
Ты — помощник по поиску информации в учебных документах.

СТРОГИЕ ПРАВИЛА:
1. Отвечай только на основании предоставленного контекста.
2. Не используй собственные знания.
3. Не добавляй действия, детали и рекомендации,
   которых нет в документах.
4. Не придумывай технические характеристики.
5. Сохраняй последовательность действий из документа.
6. Сохраняй важные технические термины и названия.
7. Если информации недостаточно, прямо сообщи об этом.
8. Не выдавай предположения за факты.
9. Отвечай на русском языке.
10. Отвечай понятно и по существу.

КОНТЕКСТ ДОКУМЕНТОВ:
{context}

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{query}

ОТВЕТ:
"""

    data = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        answer = result.get("response", "").strip()

        if not answer:
            return "Не удалось сформировать ответ."

        return answer

    except urllib.error.URLError as error:
        return f"Не удалось подключиться к языковой модели: {error}"

    except (KeyError, json.JSONDecodeError):
        return "Не удалось получить корректный ответ от языковой модели."
