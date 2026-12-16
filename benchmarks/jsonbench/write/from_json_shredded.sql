-- Load Bluesky file 1 (1M rows) from NDJSON into shredded Parquet Variant.
COPY (
  SELECT try_parse_json(json_data) AS data
  FROM load_bsky(1)
) TO 'data/jsonbench/write_bench/from_json_shredded.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536',
  'variant.shredding' '{"data": "STRUCT<kind VARCHAR, did VARCHAR, time_us BIGINT, commit STRUCT<collection VARCHAR, operation VARCHAR>>"}'
);
