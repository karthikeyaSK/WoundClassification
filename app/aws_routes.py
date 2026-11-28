"""Backend-mediated AWS Lambda inference.

The Streamlit browser never receives AWS credentials. The FastAPI backend uses
the standard boto3 credential chain (local shared profile or an AWS IAM role).
"""
import base64
import json
import os
import time

import boto3
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/aws", tags=["AWS inference"])


def _lambda_config():
    function_name = os.getenv("AWS_LAMBDA_FUNCTION_NAME", "").strip()
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-southeast-2"
    return function_name, region


@router.get("/status")
def aws_status():
    function_name, region = _lambda_config()
    try:
        credentials_available = boto3.Session().get_credentials() is not None
    except Exception:
        credentials_available = False
    return {
        "configured": bool(function_name),
        "credentials_available": credentials_available,
        "function_name": function_name or None,
        "region": region,
        "model": "mobilenetv3_large",
    }


@router.post("/predict")
async def aws_predict(file: UploadFile = File(...)):
    function_name, region = _lambda_config()
    if not function_name:
        raise HTTPException(status_code=503, detail="AWS_LAMBDA_FUNCTION_NAME is not configured.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    boundary = "----WoundVisionAwsBoundary"
    filename = (file.filename or "upload.jpg").replace('"', "")
    content_type = file.content_type or "application/octet-stream"
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    multipart = header + raw + f"\r\n--{boundary}--\r\n".encode("utf-8")

    event = {
        "version": "2.0",
        "routeKey": "POST /predict",
        "rawPath": "/predict",
        "rawQueryString": "",
        "headers": {"content-type": f"multipart/form-data; boundary={boundary}"},
        "body": base64.b64encode(multipart).decode("ascii"),
        "isBase64Encoded": True,
        "requestContext": {
            "http": {
                "method": "POST",
                "path": "/predict",
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "WoundVision-backend",
            }
        },
    }

    started = time.perf_counter()
    try:
        client = boto3.client("lambda", region_name=region)
        response = client.invoke(
            FunctionName=function_name,
            InvocationType="RequestResponse",
            Payload=json.dumps(event).encode("utf-8"),
        )
        payload = json.loads(response["Payload"].read().decode("utf-8") or "{}")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AWS Lambda invocation failed: {exc}")

    elapsed_ms = (time.perf_counter() - started) * 1000
    if response.get("FunctionError"):
        raise HTTPException(status_code=502, detail=f"Lambda execution error: {payload}")

    status_code = int(payload.get("statusCode", 502))
    body = payload.get("body", "{}")
    try:
        result = json.loads(body) if isinstance(body, str) else body
    except (TypeError, ValueError):
        result = {"detail": str(body)}

    if status_code < 200 or status_code >= 300:
        detail = result.get("detail", result) if isinstance(result, dict) else result
        raise HTTPException(status_code=status_code, detail=detail)

    if isinstance(result, dict):
        result["inference_target"] = "aws_lambda"
        result["lambda_round_trip_ms"] = round(elapsed_ms, 2)
    return JSONResponse(content=result)
