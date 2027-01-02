"""Zero-proxy botocore hook example against AWS Bedrock or converse-local."""

from __future__ import annotations

import os

import boto3

from prefixbrace import attach_botocore, format_text


def main() -> None:
    os.environ.setdefault("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "http://127.0.0.1:8787")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

    static_system = (
        "You are a concise cloud engineering assistant. Follow AWS best practices. " * 70
    )
    client = boto3.client("bedrock-runtime")
    try:
        with attach_botocore(client, session_id="quickstart") as probe:
            for prompt in ("Say hello.", "Say hello again."):
                client.converse(
                    modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
                    system=[
                        {"text": static_system},
                        {"cachePoint": {"type": "default"}},
                    ],
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                )
            print(format_text(probe.report()))
    finally:
        client.close()


if __name__ == "__main__":
    main()
