-- Write `bluesky` with the five shredded JSONBench fields.
COPY bluesky TO 'data/jsonbench/write_bench/shredded.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536',
  'variant.shredding' '{"data": "STRUCT<kind VARCHAR, did VARCHAR, time_us BIGINT, commit STRUCT<collection VARCHAR, operation VARCHAR>>"}'
);
