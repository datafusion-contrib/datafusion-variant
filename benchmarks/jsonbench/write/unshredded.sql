-- Write `bluesky` as unshredded Parquet Variant.
COPY bluesky TO 'data/jsonbench/write_bench/unshredded.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536'
);
