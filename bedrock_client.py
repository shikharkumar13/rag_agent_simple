"""
Everything that talks to Amazon Bedrock lives in this one file.

    embed_text(text)                 -> 1024 numbers   (Titan Text Embeddings V2, InvokeModel API)
    ask_ai(system_prompt, messages)  -> reply text     (a chat model such as Claude, Converse API)

There is no API key anywhere. boto3 finds AWS credentials by itself, in this order:
environment variables, your ~/.aws profile (`aws login` / `aws configure`), and
finally the IAM role of the machine it runs on (EC2 instance profile, Lambda role).
"""

import json
from functools import lru_cache

import boto3
from botocore.config import Config

import config


@lru_cache(maxsize=1)   # create the client once, then reuse it
def runtime():
    """A client for the `bedrock-runtime` endpoint: the one that runs models."""
    return boto3.client(
        "bedrock-runtime",
        region_name=config.AWS_REGION,
        # "adaptive" retries throttling and busy-server errors, waiting longer each time.
        config=Config(retries={"max_attempts": 5, "mode": "adaptive"}, read_timeout=120),
    )


# ---------------------------------------------------------------- Embeddings

def embed_text(text):
    """Turn one text into a vector with Titan Text Embeddings V2.

    InvokeModel takes the model's own JSON body. For Titan V2 that is:
        inputText   the text (up to 8,192 tokens)
        dimensions  256, 512 or 1024
        normalize   True -> every vector has length 1, so dot product == cosine similarity
    """
    body = {"inputText": text, "dimensions": config.EMBED_DIMENSIONS, "normalize": True}
    response = runtime().invoke_model(
        modelId=config.EMBED_MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(response["body"].read())["embedding"]


# ---------------------------------------------------------------- Chat (Converse API)

def ask_ai(system_prompt, messages, max_tokens=None):
    """Send a conversation to the chat model and return its reply as text.

    Same inputs as rag.ask_ai(): `messages` is [{"role": "user"|"model", "text": "..."}].
    The Converse API wants:
      - the system prompt in its own `system` field (not as a message),
      - roles "user" / "assistant", strictly alternating and starting with "user",
      - each message's content as a LIST of blocks: [{"text": "..."}].
    """
    chat = [
        {"role": "assistant" if m["role"] == "model" else "user", "content": [{"text": m["text"]}]}
        for m in messages
    ]
    inference = {"maxTokens": max_tokens or config.MAX_TOKENS}
    if config.TEMPERATURE is not None:
        inference["temperature"] = config.TEMPERATURE

    request = {
        "modelId": config.CHAT_MODEL_ID,
        "system": [{"text": system_prompt}],
        "messages": chat,
        "inferenceConfig": inference,
    }
    if config.GUARDRAIL_ID:   # optional: Bedrock Guardrails check the input AND the output
        request["guardrailConfig"] = {
            "guardrailIdentifier": config.GUARDRAIL_ID,
            "guardrailVersion": config.GUARDRAIL_VERSION,
            "trace": "disabled",   # "enabled" would echo blocked personal data back in the response
        }

    response = runtime().converse(**request)
    # The reply is a list of content blocks; keep the text ones and join them.
    blocks = response["output"]["message"]["content"]
    return "".join(block.get("text", "") for block in blocks).strip()
