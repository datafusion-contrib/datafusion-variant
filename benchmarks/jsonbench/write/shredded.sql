-- Write an existing Variant table (`bluesky`) as shredded Parquet Variant
-- using the five JSONBench query fields (matching `load.sh shredded`).
-- Pair with:
--   - `unshredded/create.sql` to measure Variant -> shredded Parquet writing
--   - `shredded/create.sql` to measure re-shredding an already-shredded table
--     (exercises the `unshred_variant` -> `shred_variant` path; arrow-rs#8153)
COPY bluesky TO 'data/jsonbench/write_bench/shredded.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536',
  'variant.shredding' '{"data": "STRUCT<kind VARCHAR, did VARCHAR, time_us BIGINT, commit STRUCT<collection VARCHAR, operation VARCHAR>>"}'
);
