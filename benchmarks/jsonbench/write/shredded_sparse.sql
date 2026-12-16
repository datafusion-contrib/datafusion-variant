-- Write `bluesky` with the five JSONBench fields plus sparse `commit.record.text` (~9% non-null, posts only).
COPY bluesky TO 'data/jsonbench/write_bench/shredded_sparse.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536',
  'variant.shredding' '{"data": "STRUCT<kind VARCHAR, did VARCHAR, time_us BIGINT, commit STRUCT<collection VARCHAR, operation VARCHAR, record STRUCT<text VARCHAR>>>"}'
);
