"""
AWS Lambda handler: answer a question with a Bedrock Knowledge Base (RetrieveAndGenerate).

API Gateway (HTTP API) sends:   POST /ask   {"question": "...", "sessionId": "<optional>"}
We return:                      {"answer": "...", "sources": ["s3://..."], "sessionId": "..."}

Environment variables (Lambda -> Configuration -> Environment variables):
    KB_ID       the knowledge base ID, e.g. ABCDEFGHIJ
    MODEL_ARN   the model that writes the answer, e.g.
                arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-6
    API_KEY     optional: if set, callers must send it in an "x-api-key" header
"""

import base64
import hmac
import json
import os

import boto3

# Created once per Lambda container, then reused by every request it serves.
client = boto3.client("bedrock-agent-runtime")
KB_ID = os.environ["KB_ID"]
MODEL_ARN = os.environ["MODEL_ARN"]
API_KEY = os.environ.get("API_KEY", "")


def reply(status, body):
    return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def lambda_handler(event, context):
    # HTTP APIs pass header names in lower case.
    sent_key = (event.get("headers") or {}).get("x-api-key", "")
    if API_KEY and not hmac.compare_digest(sent_key.encode(), API_KEY.encode()):
        return reply(401, {"error": "Missing or wrong x-api-key header."})

    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):      # API Gateway base64-encodes some request bodies
        raw = base64.b64decode(raw).decode("utf-8")
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return reply(400, {"error": "The request body must be JSON."})

    question = str(body.get("question", "")).strip()
    if len(question.split()) < 2 or len(question) > 1000:
        return reply(400, {"error": "Ask a full question of at most 1000 characters."})

    request = {
        "input": {"text": question},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": KB_ID,
                "modelArn": MODEL_ARN,
                "retrievalConfiguration": {"vectorSearchConfiguration": {"numberOfResults": 4}},
                "generationConfiguration": {"inferenceConfig": {"textInferenceConfig": {"maxTokens": 600}}},
            },
        },
    }
    if body.get("sessionId"):            # reuse Bedrock's session for follow-up questions
        request["sessionId"] = body["sessionId"]

    try:
        response = client.retrieve_and_generate(**request)
    except client.exceptions.ValidationException as error:   # e.g. an expired sessionId
        return reply(400, {"error": str(error)})

    sources = []
    for citation in response.get("citations", []):
        for ref in citation.get("retrievedReferences", []):
            uri = ref.get("location", {}).get("s3Location", {}).get("uri")
            if uri and uri not in sources:
                sources.append(uri)

    return reply(200, {"answer": response["output"]["text"], "sources": sources,
                       "sessionId": response.get("sessionId")})
