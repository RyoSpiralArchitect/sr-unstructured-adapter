"""Self-contained Spark readback for the bounded SR profile. No Spark import at package load."""


def register_snapshot(spark, manifest_text, archive_id, base_uri, *, namespace=None, external=False):
    """Verify every typed value before optional registration. Never replace an existing table.

    Used both from Python and as a standalone generated notebook cell. The
    driver iterates all rows. Designed for these bounded ledgers, not arbitrary
    warehouses. For remote runs the caller must control the pinned staging
    area and have access to the target catalog.
    """
    import hashlib
    import json
    import re

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    if digest(manifest_text.encode()) != archive_id:
        raise ValueError("Snapshot pin mismatch")
    manifest = json.loads(manifest_text)
    if manifest["profile"] != "sr_database/1" or manifest["format"] not in ("delta", "parquet"):
        raise ValueError("Unknown SR database profile")
    if namespace is not None and not re.fullmatch(r"[A-Za-z0-9_]{1,128}(\.[A-Za-z0-9_]{1,128})?", namespace):
        raise ValueError("Specify an existing schema or catalog.schema")
    if external and (not namespace or manifest["format"] != "delta"
                     or not re.fullmatch(r"abfss://[a-z0-9-]+@[a-z0-9]+\.dfs\.core\.windows\.net/[a-zA-Z0-9_/-]+",
                                         base_uri)):
        raise ValueError("External registration requires a pinned Azure Delta location")
    uri = base_uri.rstrip("/")
    columns = {"TEXT": "string", "INTEGER": "bigint", "BLOB": "binary"}

    def verify(df, meta):
        if df.dtypes != [(c["name"], columns[c["type"]]) for c in meta["columns"]]:
            raise ValueError("Spark table column mismatch")
        hashes = []
        for row in df.toLocalIterator():
            values = [{"binary": digest(v)} if isinstance(v, (bytes, bytearray)) else v for v in row]
            hashes.append(hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":"),
                                                    allow_nan=False).encode()).digest())
        if len(hashes) != meta["rows"] or digest(b"".join(sorted(hashes))) != meta["rows_sha256"]:
            raise ValueError("Spark table row digest mismatch")

    tables = {}
    for name, meta in manifest["tables"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,95}", name):
            raise ValueError("Invalid family name")
        folder = uri + "/Tables/" + name
        frame = spark.read.format(manifest["format"]).load(folder)
        verify(frame, meta)
        tables[name] = {"rows": meta["rows"], "digest": meta["rows_sha256"], "verified": True}
    if namespace:
        for name, meta in manifest["tables"].items():
            folder = uri + "/Tables/" + name
            components = namespace.split(".") + ["sr_" + archive_id[:16] + "_" + name]
            table = ".".join("`" + field + "`" for field in components)
            if not spark.catalog.tableExists(table):
                if external:
                    spark.sql(f"CREATE TABLE {table} USING DELTA LOCATION '{folder}'")
                else:
                    (spark.read.format(manifest["format"]).load(folder)
                     .write.format("delta").mode("errorifexists").saveAsTable(table))
            if external:
                detail = spark.sql(f"DESCRIBE DETAIL {table}").first()
                if detail["location"].rstrip("/") != folder or detail["format"] != "delta":
                    raise ValueError("Existing external table points to a different location")
            verify(spark.table(table), meta)
            tables[name]["registered"] = table
    return {"archive_id": archive_id, "database_id": manifest["database_id"], "tables": tables}
