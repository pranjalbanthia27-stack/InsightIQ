import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()


class LLMProvider:

    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv("GROQ_MODEL")
        self.client = None

        if self.api_key and self.model:
            self.client = Groq(
                api_key=self.api_key,
                timeout=15.0,
                max_retries=0
            )

    def is_available(self):
        return self.client is not None

    def generate(self, prompt, system_prompt=None):

        if not self.is_available():
            return None

        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=1024
            )

            return response.choices[0].message.content

        except Exception:
            return None