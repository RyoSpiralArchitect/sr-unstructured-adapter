"""Explicit, versioned OneLake/ADLS staging with separate Spark registration.

The transport does not change a catalog. A generated notebook cell can be
run in the destination workspace after verifying the immutable upload.
"""
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from .database_spark import register_snapshot
from .fabric import FabricTarget
from .fabric_runtime import MAX_READ_BYTES, _Session
from .knowledge import sha256
from .knowledge_store import _reserve_receipt, atomic_json
from .portable_database import manifest_for_database, verify_database
from .tables import canonical_json


def _match(pattern, text):
    return type(text) is str and re.fullmatch(pattern, text)


def _location(target, archive_id):
    if type(target) is not dict or not _match("[0-9a-f]{64}", archive_id):
        raise ValueError("Supply a target and archive ID")
    service = target.get("service")
    prefix = target.get("prefix")
    if not _match(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", prefix) or len(prefix) > 256:
        raise ValueError("Use a short relative staging prefix")
    if service == "fabric" and set(target) == {"service", "prefix", "lakehouse"}:
        t = FabricTarget.model_validate(target["lakehouse"])
        if prefix.split("/", 1)[0] != "sr-adapter":
            prefix = "sr-adapter/" + prefix
        root = f"Files/{prefix}/{archive_id}"
        host = f"{t.workspace_id}@{urlsplit(t.onelake_endpoint).hostname}/{t.lakehouse_id}"
        return root, f"abfss://{host}/{root}", t.schema_name
    required = {"service", "prefix", "filesystem", "account"}
    if service == "databricks":
        required.add("namespace")
    if (service not in ("adls", "databricks") or set(target) != required
            or not _match("[a-z0-9]{3,24}", target.get("account"))
            or not _match("[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", target.get("filesystem"))
            or "--" in target["filesystem"]
            or service == "databricks" and not _match(r"[a-zA-Z0-9_]{1,100}\.[a-zA-Z0-9_]{1,100}", target.get("namespace"))):
        raise ValueError("Invalid ADLS Gen2 or Databricks external table target")
    root = prefix + "/" + archive_id
    host = f"{target['filesystem']}@{target['account']}.dfs.core.windows.net"
    return root, f"abfss://{host}/{root}", target.get("namespace")


def staging_plan(directory, target, *, expected_id, notebook=None):
    """No network. The optional generated Python file has no secrets or input rows."""
    path, uri, namespace = _location(target, expected_id)
    info = verify_database(directory, expected_id=expected_id)
    external = target["service"] == "databricks"
    if external and info["format"] != "delta":
        raise ValueError("Use Delta for Databricks external registration")
    raw = (Path(directory)/"manifest.json").read_text(encoding="utf-8")
    if sha256(raw.encode()) != expected_id:
        raise ValueError("Staging manifest changed")
    if notebook is not None:
        with Path(notebook).open("x", encoding="utf-8") as stream:
            stream.write("# Review in a Spark notebook. The host supplies spark. Uses an existing namespace.\n")
            stream.write(inspect.getsource(register_snapshot))
            stream.write(f"\nresult = register_snapshot(spark, {raw!r}, {expected_id!r}, {uri!r},\n"
                         f"                           namespace={namespace!r}, external={external!r})\nprint(result)\n")
    return {**info, "status": "prepared", "service": target["service"], "staging_path": path,
            "spark_uri": uri, "namespace": namespace, "catalog": "not_registered",
            "table_prefix": f"sr_{expected_id[:16]}_" if namespace else None}


class _AzureStorage:
    def __init__(self, filesystem):
        self.fs = filesystem

    def mkdir(self, path):
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

        directory = self.fs.get_directory_client(path)
        try:
            directory.create_directory(etag="*", match_condition=MatchConditions.IfMissing)
        except (ResourceExistsError, ResourceModifiedError):
            directory.get_directory_properties()

    def upload(self, path, data):
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

        file = self.fs.get_file_client(path)
        try:
            file.upload_data(data, overwrite=False)
            status = "uploaded_and_verified"
        except (ResourceExistsError, ResourceModifiedError):
            status = "already_present_verified"
        if self.read(path) != data:
            raise ValueError("Conflicting storage path or incomplete upload")
        return status

    def read(self, path):
        file = self.fs.get_file_client(path)
        if file.get_file_properties().size > MAX_READ_BYTES:
            raise ValueError("Expected a bounded staging file")
        return file.download_file().readall()


class _OneLakeStorage:
    def __init__(self, session):
        self.session = session

    def mkdir(self, path):
        if path != "Files":
            self.session.directory(path)

    def upload(self, path, data):
        return self.session.upload(path, data)

    def read(self, path):
        return self.session.read(self.session.path(path)).content


@contextmanager
def _storage(target, credential, transport, service_client):
    if target["service"] == "fabric":
        session = _Session(FabricTarget.model_validate(target["lakehouse"]), credential, transport)
        try:
            session.check_target()
            yield _OneLakeStorage(session)
        finally:
            session.close()
    else:
        owned = service_client is None
        close_credential = owned and credential is None
        try:
            if owned:
                from azure.identity import DefaultAzureCredential
                from azure.storage.filedatalake import DataLakeServiceClient

                if credential is None:
                    credential = DefaultAzureCredential()
                service_client = DataLakeServiceClient(
                    account_url=f"https://{target['account']}.dfs.core.windows.net", credential=credential,
                    retry_total=0, connection_timeout=30, read_timeout=60)
            yield _AzureStorage(service_client.get_file_system_client(target["filesystem"]))
        finally:
            if owned and service_client is not None:
                service_client.close()
            if close_credential and credential is not None:
                credential.close()


def stage_database(directory, target, *, expected_id, receipt, credential=None, transport=None, service_client=None):
    """Explicit write. Publish data, then Delta logs and finally a pinned archive manifest."""
    plan = staging_plan(directory, target, expected_id=expected_id)
    data = manifest_for_database(directory, expected_id=expected_id)
    root = Path(directory)
    files = {**data["files"], "manifest.json": expected_id}
    if any((root/name).stat().st_size > MAX_READ_BYTES for name in files):
        raise ValueError("Per-file limit for cloud staging is 64 MiB")
    report = {**plan, "status": "running", "files": []}
    path = _reserve_receipt(receipt, report)
    try:
        with _storage(target, credential, transport, service_client) as storage:
            made = set()
            for key in sorted(files, key=lambda k: (k == "manifest.json", "_delta_log/" in k, k)):
                dest = plan["staging_path"] + "/" + key
                parts = dest.split("/")
                for i in range(1, len(parts)):
                    item = "/".join(parts[:i])
                    if item not in made:
                        storage.mkdir(item)
                        made.add(item)
                body = (root/key).read_bytes()
                if sha256(body) != files[key]:
                    raise ValueError("Source changed after staging validation")
                status = storage.upload(dest, body)
                report["files"].append({"name": key, "sha256": files[key], "status": status})
                atomic_json(path, report)
        report["status"] = "committed"
    except Exception as exc:
        report.update(status="incomplete", error_type=type(exc).__name__)
        atomic_json(path, report)
        raise RuntimeError("Staging incomplete. Inspect the reserved receipt.") from None
    atomic_json(path, report)
    return report


def fetch_database(target, directory, *, expected_id, credential=None, transport=None, service_client=None):
    """Read only the exact pinned version. Reject paths outside the closed file profile."""
    path, _, _ = _location(target, expected_id)
    output = Path(directory)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    with _storage(target, credential, transport, service_client) as storage:
        raw = storage.read(path+"/manifest.json")
        if len(raw) > 16*1024*1024 or sha256(raw) != expected_id:
            raise ValueError("Remote manifest identity mismatch")
        data = json.loads(raw)
        if canonical_json(data) != raw or data.get("profile") != "sr_database/1":
            raise ValueError("Expected a canonical SR database manifest")
        for key, digest in data["files"].items():
            if not _match(r"Tables/[a-z][a-z0-9_]{0,95}/(part-[A-Za-z0-9._-]+\.parquet|_delta_log/0{20}\.json)", key):
                raise ValueError("Unknown remote database path")
            body = storage.read(path+"/"+key)
            if sha256(body) != digest:
                raise ValueError("Remote file digest mismatch")
            dest = output/key
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(body)
        with (output/"manifest.json").open("xb") as stream:
            stream.write(raw)
    return verify_database(output, expected_id=expected_id)
