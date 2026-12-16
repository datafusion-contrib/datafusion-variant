# JSONBench on Parquet Variant

The five [JSONBench queries](https://github.com/ClickHouse/JSONBench/blob/e6c7c98dc766394d51f7d506a3dd2b5d51165d70/clickhouse/queries.sql)
over the Bluesky events, stored as Parquet Variant in three layouts
([#175](https://github.com/datafusion-contrib/datafusion-variant/issues/175))
and run with `dfv`:

| Layout | Fields shredded |
| --- | --- |
| `unshredded` | None |
| `shredded` | `kind`, `did`, `time_us`, `commit.collection`, `commit.operation` |
| `mixed` | As in `shredded` in every fifth file (5, 10, 15, ...), none in the rest |

Run the commands below from the repository root.

## Preparing the data

By default, `load.sh <layout>` converts Bluesky files 1 to 10 (10M rows) to
Parquet files in `data/jsonbench/<layout>`, such as
`data/jsonbench/mixed/file_0001.parquet`. It downloads any missing Bluesky files
to `data/bluesky` (about 135 MB each):

```sh
cargo build --release --bin dfv
./benchmarks/jsonbench/load.sh unshredded
./benchmarks/jsonbench/load.sh shredded
./benchmarks/jsonbench/load.sh mixed
```

The script can be configured in various way, for example to convert all 100M rows use

```sh
NUM_FILES=100 ./benchmarks/jsonbench/load.sh mixed
```

See the script source for more options.

The resulting Parquet files are Snappy encoded with 65,536-rows in each row
group and 1M rows per file.  Shredded strings are stored as `VARCHAR` and
`time_us` is `BIGINT`. Note that some source documents are truncated.

JSONBench also reports how much storage each layout takes:

```sh
du -sh data/jsonbench/*
```

## Running the queries

Create the `bluesky` table over a layout's files with `-c` before the query
files. `-i N` runs them N times in one session and prints the time of each run,
then the minimum, median, and maximum:

```sh
LAYOUT=shredded
target/release/dfv -i 10 \
  -c "CREATE EXTERNAL TABLE IF NOT EXISTS bluesky STORED AS PARQUET LOCATION 'data/jsonbench/$LAYOUT/'" \
  -f benchmarks/jsonbench/queries/q1.sql
```

The first run also creates the table. `dfv` prints the time of each statement
as well, so passing several query files times each of them.

## Queries

The queries extract `VARCHAR` and `BIGINT` values with the `:` operator and a
cast, such as `data:commit.collection::VARCHAR`, report UTC hours, and order
ties deterministically. Q5 divides each positive epoch-microsecond endpoint by 1,000
before subtracting, to count millisecond boundaries as ClickHouse's `dateDiff`
does.

## Running the write benchmarks

The scripts under `benchmarks/jsonbench/write/` benchmark Parquet Variant
writing (`COPY ... TO ... STORED AS PARQUET`) with Snappy compression and
`max_row_group_size = 65536`, matching `load.sh`. Outputs are written to
`data/jsonbench/write_bench/`.

Only `from_json_unshredded.sql` and `from_json_shredded.sql` correspond to
JSONBench's `load_time` (which ClickBench notes is not part of the original
methodology). They read Bluesky file 1 (1M rows) via `load_bsky(1)` (edit the
script to `load_bsky(1, 10)` to cover 10 files):

```sh
target/release/dfv -i 5 -f benchmarks/jsonbench/write/from_json_unshredded.sql
target/release/dfv -i 5 -f benchmarks/jsonbench/write/from_json_shredded.sql
```

Compare output file sizes from the `from_json_*` runs (parallel table-to-table
scans below reorder rows and affect `did` dictionary compression relative to
`load.sh`'s `target_partitions = 1`):

```sh
du -sh data/jsonbench/write_bench/from_json_*.parquet
```

The remaining scripts are standalone `dfv` table-to-table write benchmarks
(not part of JSONBench) that isolate Variant shredding and Parquet writing from
gzip decompression and `try_parse_json`. They read every file converted by
`load.sh` (10M rows by default; run `load.sh` with `NUM_FILES=1` to match the
1M-row scope of `from_json_*`):

```sh
# Variant -> unshredded Parquet
target/release/dfv -i 5 -f benchmarks/jsonbench/unshredded/create.sql \
  -f benchmarks/jsonbench/write/unshredded.sql

# Variant -> shredded Parquet (five JSONBench fields)
target/release/dfv -i 5 -f benchmarks/jsonbench/unshredded/create.sql \
  -f benchmarks/jsonbench/write/shredded.sql

# Variant -> shredded Parquet with a sparse field (five JSONBench fields plus
# commit.record.text, ~9% non-null, posts only)
target/release/dfv -i 5 -f benchmarks/jsonbench/unshredded/create.sql \
  -f benchmarks/jsonbench/write/shredded_sparse.sql

# Re-shredding an already-shredded Variant table
target/release/dfv -i 5 -f benchmarks/jsonbench/shredded/create.sql \
  -f benchmarks/jsonbench/write/shredded.sql
```

Sources (Apache-2.0): [JSONBench data and queries](https://github.com/ClickHouse/JSONBench).
