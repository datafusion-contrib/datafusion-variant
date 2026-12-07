-- Write an existing Variant table (`bluesky`) with a deeper shredding schema
-- that adds sparse/post-specific nested fields (`commit.record.createdAt`,
-- `commit.record.text`) alongside the five common envelope fields.
-- Many Bluesky events (likes, follows, reposts, deletes) lack `record.text`,
-- exercising missing-field and residual fallback handling during shredding.
COPY bluesky TO 'data/jsonbench/write_bench/shredded_sparse.parquet' STORED AS PARQUET
OPTIONS (
  'compression' 'snappy',
  'max_row_group_size' '65536',
  'variant.shredding' '{"data": "STRUCT<kind VARCHAR, did VARCHAR, time_us BIGINT, commit STRUCT<collection VARCHAR, operation VARCHAR, record STRUCT<\"createdAt\" VARCHAR, text VARCHAR>>>"}'
);
