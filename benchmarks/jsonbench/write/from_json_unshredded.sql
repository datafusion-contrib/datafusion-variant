-- Load Bluesky file 1 (1M rows) from NDJSON into unshredded Parquet Variant.
COPY (
  SELECT try_parse_json(json_data) AS data
  FROM load_bsky(1)
) TO 'data/jsonbench/write_bench/from_json_unshredded.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536'
);
