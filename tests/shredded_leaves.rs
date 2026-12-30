// SPDX-License-Identifier: Apache-2.0

//! Getters on shredded paths read only the shredded leaves.

use datafusion::arrow::array::{
    Array, ArrayRef, BinaryViewArray, Int64Array, RecordBatch, StructArray,
};
use datafusion::arrow::buffer::NullBuffer;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::SessionContext;
use datafusion_variant::register_all;
use parquet_variant_compute::VariantType;
use std::sync::Arc;

async fn setup() -> (SessionContext, tempfile::TempDir) {
    let mut ctx = SessionContext::new();
    register_all(&mut ctx).unwrap();
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    // `big` is unshredded and large, so reading the residual `value` column
    // is visible in `bytes_scanned`.
    ctx.sql(
        "CREATE TABLE t AS SELECT id, parse_json(
            CASE WHEN id = 3 THEN '{\"x\": \"three\", \"big\": \"' || big || '\"}'
                 WHEN id = 4 THEN '{\"big\": \"' || big || '\"}'
                 WHEN id = 5 THEN '[1, 2]'
                 WHEN id = 6 THEN NULL
                 ELSE '{\"x\": ' || id || ', \"y\": {\"z\": ' || (id * 10) || '}, \"big\": \"' || big || '\"}' END) AS v
         FROM (SELECT id, concat(md5(id::varchar), md5((id+1)::varchar), md5((id+2)::varchar), md5((id+3)::varchar), md5((id+4)::varchar), md5((id+5)::varchar), md5((id+6)::varchar), md5((id+7)::varchar)) AS big FROM generate_series(1, 2000) AS s(id))",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let path = dir.path().join("t.parquet");
    ctx.sql(&format!(
        "COPY t TO '{}' STORED AS PARQUET OPTIONS ('variant.shredding' '{{\"v\":\"STRUCT<x BIGINT, y STRUCT<z BIGINT>>\"}}')",
        path.display()
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE p STORED AS PARQUET LOCATION '{}'",
        path.display()
    ))
    .await
    .unwrap();
    (ctx, dir)
}

/// Returns the pretty-printed result and the scan's `bytes_scanned`.
async fn run(ctx: &SessionContext, sql: &str) -> (String, usize, String) {
    let df = ctx.sql(sql).await.unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    let mut bytes = 0;
    fn visit(plan: &Arc<dyn ExecutionPlan>, bytes: &mut usize) {
        if let Some(m) = plan.metrics()
            && let Some(v) = m.sum_by_name("bytes_scanned")
        {
            *bytes += v.as_usize();
        }
        for c in plan.children() {
            visit(c, bytes);
        }
    }
    visit(&plan, &mut bytes);
    let explain = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    (
        pretty_format_batches(&batches).unwrap().to_string(),
        bytes,
        explain,
    )
}

#[tokio::test]
async fn shredded_getters_read_fewer_bytes() {
    let (ctx, _dir) = setup().await;
    let filter = "WHERE id <= 6 OR id = 2000";

    let (_, full_bytes, _) = run(&ctx, "SELECT count(*) FROM p WHERE v IS NOT NULL").await;

    for sql in [
        format!("SELECT id, to_json(variant_get(v, '$.x')) AS x FROM p {filter} ORDER BY id"),
        format!("SELECT id, try_variant_get(v, '$.x', 'BIGINT') AS x FROM p {filter} ORDER BY id"),
        format!(
            "SELECT id, try_variant_get(v, '$.y.z', 'BIGINT') AS z FROM p {filter} ORDER BY id"
        ),
        format!("SELECT id, to_json(variant_get(v, '$.y')) AS y FROM p {filter} ORDER BY id"),
        "SELECT sum(try_variant_get(v, '$.x', 'BIGINT')) AS s FROM p".to_string(),
    ] {
        let (result, bytes, explain) = run(&ctx, &sql).await;
        // Reference: the same query against the in-memory table.
        let reference_sql = sql.replace("FROM p", "FROM t");
        let (expected, _, _) = run(&ctx, &reference_sql).await;
        println!("{sql}\n{explain}{result}\nbytes_scanned={bytes} (full={full_bytes})\n");
        assert_eq!(result, expected, "{sql}");
        assert!(
            bytes * 3 < full_bytes,
            "{sql}: scanned {bytes} bytes, full read is {full_bytes}"
        );
    }
}

/// The `value` column of a shredded field is optional in the Variant spec.
/// `COPY` always writes it, so this test builds the file by hand.
#[tokio::test]
async fn shredded_field_without_value_column() {
    // Rows: {"x": 1}, {}, NULL
    let x: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, None]));
    let x = StructArray::from(vec![(
        Arc::new(Field::new("typed_value", DataType::Int64, true)),
        x,
    )]);
    let typed_value = StructArray::from(vec![(
        Arc::new(Field::new("x", x.data_type().clone(), false)),
        Arc::new(x) as ArrayRef,
    )]);
    // Version 1 metadata with the single field name "x".
    let metadata = BinaryViewArray::from(vec![b"\x01\x01\x00\x01x".as_slice(); 3]);
    let v = StructArray::new(
        vec![
            Field::new("metadata", DataType::BinaryView, false),
            Field::new("typed_value", typed_value.data_type().clone(), true),
        ]
        .into(),
        vec![Arc::new(metadata), Arc::new(typed_value)],
        Some(NullBuffer::from(vec![true, true, false])),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("v", v.data_type().clone(), true).with_extension_type(VariantType),
    ]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(v)]).unwrap();
    let file = tempfile::Builder::new()
        .suffix(".parquet")
        .tempfile()
        .unwrap();
    let mut writer = ArrowWriter::try_new(file.reopen().unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let mut ctx = SessionContext::new();
    register_all(&mut ctx).unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE p STORED AS PARQUET LOCATION '{}'",
        file.path().display()
    ))
    .await
    .unwrap();
    let (result, _, _) = run(
        &ctx,
        "SELECT try_variant_get(v, '$.x', 'BIGINT') AS typed,
                try_variant_get(v, '$.x', 'VARCHAR') AS converted,
                to_json(variant_get(v, '$.x')) AS json
         FROM p",
    )
    .await;
    assert_eq!(
        result,
        "\
+-------+-----------+------+
| typed | converted | json |
+-------+-----------+------+
| 1     | 1         | 1    |
|       |           |      |
|       |           |      |
+-------+-----------+------+"
    );
}

/// Prints whether a filter on a shredded getter reaches the scan and prunes
/// row groups. Exploratory: documents current behavior.
#[tokio::test]
async fn shredded_getter_filter_pruning() {
    let (ctx, dir) = setup().await;
    let path = dir.path().join("rg.parquet");
    ctx.sql(&format!(
        "COPY t TO '{}' STORED AS PARQUET OPTIONS ('variant.shredding' '{{\"v\":\"STRUCT<x BIGINT>\"}}', 'max_row_group_size' '100')",
        path.display()
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE rg STORED AS PARQUET LOCATION '{}'",
        path.display()
    ))
    .await
    .unwrap();
    for sql in [
        "SELECT count(*) FROM rg WHERE try_variant_get(v, '$.x', 'BIGINT') > 1990",
        "SELECT count(*) FROM rg WHERE get_field(v, 'typed_value', 'x', 'typed_value') > 1990",
    ] {
        let df = ctx.sql(&format!("EXPLAIN ANALYZE {sql}")).await.unwrap();
        let out = pretty_format_batches(&df.collect().await.unwrap())
            .unwrap()
            .to_string();
        println!("{sql}");
        for line in out
            .lines()
            .filter(|l| l.contains("DataSourceExec") || l.contains("FilterExec"))
        {
            for part in line.split(", ") {
                if part.contains("row_groups_pruned")
                    || part.contains("predicate")
                    || part.contains("FilterExec")
                    || part.contains("bytes_scanned")
                    || part.contains("output_rows")
                {
                    println!("  {}", part.trim());
                }
            }
        }
    }
}
