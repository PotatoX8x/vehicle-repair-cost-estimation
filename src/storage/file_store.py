"""Blob storage for photos and generated files.

Production talks to SeaweedFS through its S3 gateway, so the same code would
work against any S3-compatible store. Tests use the in-memory store.
"""

import logging
import time
from collections.abc import Sequence
from typing import Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

# The most keys one S3 DeleteObjects request takes
DELETE_BATCH = 1000


class FileStore(Protocol):
    def ensure_bucket(self) -> None: ...

    def ping(self) -> None:
        """Raise when the store cannot be reached."""
        ...

    def put(self, key: str, data: bytes, content_type: str) -> None: ...

    def get(self, key: str) -> bytes:
        """Return the object's bytes; raise ``FileNotFoundError`` if absent."""
        ...

    def delete(self, keys: Sequence[str]) -> None:
        """Remove the objects; keys that are already gone are no error."""
        ...


class S3FileStore:
    """``FileStore`` over the S3 API (SeaweedFS S3 gateway)."""

    def __init__(
        self,
        endpoint_url: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str = "us-east-1",
    ) -> None:
        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            # SeaweedFS serves buckets as paths, not as subdomains
            config=Config(
                s3={"addressing_style": "path"}, retries={"max_attempts": 3}, connect_timeout=5
            ),
        )

    def ensure_bucket(self, wait_seconds: float = 60.0) -> None:
        """Create the bucket if it does not exist, waiting for the store to come up.

        SeaweedFS takes a few seconds to elect a master and start its gateway,
        and Compose starts the API alongside it.
        """
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                self._client.head_bucket(Bucket=self.bucket)
                return
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchBucket"}:
                    self._client.create_bucket(Bucket=self.bucket)
                    logger.info("Created bucket %s", self.bucket)
                    return
                error: Exception = exc
            except BotoCoreError as exc:
                error = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(f"File store is unreachable: {error}") from error
            logger.info("Waiting for the file store: %s", error)
            time.sleep(2)

    def ping(self) -> None:
        self._client.head_bucket(Bucket=self.bucket)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, key: str) -> bytes:
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey"}:
                raise FileNotFoundError(key) from exc
            raise
        return response["Body"].read()

    def delete(self, keys: Sequence[str]) -> None:
        keys = list(keys)
        for start in range(0, len(keys), DELETE_BATCH):
            batch = keys[start:start + DELETE_BATCH]
            response = self._client.delete_objects(
                Bucket=self.bucket,
                Delete={"Objects": [{"Key": key} for key in batch], "Quiet": True},
            )
            errors = response.get("Errors") or []
            if errors:
                raise OSError(f"Could not delete {len(errors)} object(s), e.g. {errors[0]}")


class InMemoryFileStore:
    """``FileStore`` kept in a dict, for tests and quick local runs."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}

    def ensure_bucket(self) -> None:
        return None

    def ping(self) -> None:
        return None

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.objects[key] = (data, content_type)

    def get(self, key: str) -> bytes:
        try:
            return self.objects[key][0]
        except KeyError:
            raise FileNotFoundError(key) from None

    def delete(self, keys: Sequence[str]) -> None:
        for key in keys:
            self.objects.pop(key, None)
