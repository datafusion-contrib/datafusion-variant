-- End-to-end NDJSON -> unshredded Parquet Variant ingest (file 1, 1M rows).
-- Includes gzip decompression, `try_parse_json`, and Parquet encoding.
-- Edit `load_bsky(1)` (e.g. `load_bsky(1, 10)`) to scale across multiple files.
COPY (
  SELECT try_parse_json(json_data) AS data
  FROM load_bsky(1)
) TO 'data/jsonbench/write_bench/from_json_unshredded.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536'
);
