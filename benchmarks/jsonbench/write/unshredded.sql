-- Write an existing Variant table (`bluesky`) as unshredded Parquet Variant.
-- Pair with `unshredded/create.sql` to isolate Parquet Variant writing from
-- gzip decompression and `try_parse_json`.
COPY bluesky TO 'data/jsonbench/write_bench/unshredded.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536'
);
