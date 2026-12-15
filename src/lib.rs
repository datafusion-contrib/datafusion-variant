// SPDX-License-Identifier: Apache-2.0

//! Semi-structured data support for [Apache DataFusion] and [Apache
//! Parquet] .
//!
//! [Variant]  is a semi-structured data type that can represent JSON-like data in a
//! compact binary format.
//!
//! To use Variant in DataFusion, register the type and functions with a
//! [`SessionContext`] by calling [`register_all`]:
//!
//! ```
//! use datafusion::prelude::*;
//! use datafusion_variant::register_all;
//!
//! # #[tokio::main]
//! # async fn main() -> datafusion::error::Result<()> {
//! let mut ctx = SessionContext::new();
//! register_all(&mut ctx)?;
//!
//! ctx.sql(r#"SELECT parse_json('{"service":"api","status":200}'):status::BIGINT"#)
//!     .await?
//!     .show()
//!     .await?;
//! # Ok(())
//! # }
//! ```
//!
//! See the [user guide] for the SQL reference, cookbook, and Spark
//! compatibility notes.
//!
//! [Variant]: https://parquet.apache.org/docs/file-format/types/variantencoding/
//! [Apache DataFusion]: https://datafusion.apache.org/
//! [Apache Parquet]: https://parquet.apache.org/
//! [user guide]: https://datafusion-contrib.github.io/datafusion-variant/

#![warn(clippy::all)]

#[cfg(doctest)]
#[doc = include_str!("../docs/getting-started.md")]
struct GettingStartedDoctests;

mod shared;
mod shredding;
mod sql_type;

mod expr_adapter;
mod expr_planner;
mod is_valid_variant;
mod is_variant_null;
mod parse_json;
mod path_edit;
mod schema_of_variant;
mod to_json;
mod variant_array_append;
mod variant_conversion;
mod variant_delete;
mod variant_display;
mod variant_explode;
mod variant_get;
mod variant_get_rewrite;
mod variant_list_construct;
mod variant_object_construct;
mod variant_object_insert;
mod variant_object_keys;
mod variant_path;
mod variant_type;

pub use expr_adapter::{VariantExprAdapterFactory, VariantListingTableFactory};
pub use expr_planner::*;
pub use is_valid_variant::*;
pub use is_variant_null::*;
pub use parse_json::*;
pub use schema_of_variant::*;
pub use to_json::*;
pub use variant_array_append::*;
pub use variant_conversion::*;
pub use variant_delete::*;
pub use variant_explode::*;
pub use variant_get::*;
pub use variant_get_rewrite::*;
pub use variant_list_construct::*;
pub use variant_object_construct::*;
pub use variant_object_insert::*;
pub use variant_object_keys::*;
pub use variant_type::*;

use datafusion::error::Result;
use datafusion::execution::{FunctionRegistry, SessionStateBuilder};
use datafusion::logical_expr::{AggregateUDF, ScalarUDF};
use datafusion::prelude::SessionContext;
use std::sync::Arc;

/// Register all Variant functionality with a DataFusion [`SessionContext`]
///
/// This is the Spark 4.2 surface installed by [`register_spark`], plus
/// `variant_delete`, `variant_array_append` and `try_variant_array_append` from
/// Spark 4.3 and this crate's own functions.
///
/// JSON display applies to DataFusion's extension-aware formatters, including
/// `DataFrame::show` and `DataFrame::to_string`.
/// `DESCRIBE`, `SHOW COLUMNS`, and `information_schema.columns` report top-level
/// Variant fields as `Variant`.
/// Parquet `COPY` supports `variant.shredding`, mapping column names to SQL types.
/// Tables made with `CREATE EXTERNAL TABLE ... STORED AS PARQUET` read files
/// whose Variant shredding layouts differ; see [`VariantListingTableFactory`].
///
/// Existing functions with the same names, the Variant extension registration,
/// and the session's type planner are replaced. The session's `PARQUET` table
/// factory is wrapped, not replaced. Call during session setup, before
/// preparing statements: installing the type planner rebuilds the session state
/// and clears prepared statements.
pub fn register_all(ctx: &mut SessionContext) -> Result<()> {
    register_spark(ctx, SparkVersion::V4_2)?;
    for udf in [
        ScalarUDF::new_from_impl(VariantDeleteUdf::default()),
        ScalarUDF::new_from_impl(VariantArrayAppendUdf::default()),
        ScalarUDF::new_from_impl(TryVariantArrayAppendUdf::default()),
        ScalarUDF::new_from_impl(VariantObjectConstruct::default()),
        ScalarUDF::new_from_impl(VariantObjectKeys::default()),
        ScalarUDF::new_from_impl(VariantObjectInsert::default()),
        ScalarUDF::new_from_impl(VariantListConstruct::default()),
    ] {
        ctx.register_udf(Arc::new(udf))?;
    }
    Ok(())
}

/// Apache Spark release whose Variant SQL surface [`register_spark`] installs
///
/// A release is added once all of its Variant functions are implemented. See
/// [later Spark releases] for what each adds.
///
/// [later Spark releases]: https://datafusion-contrib.github.io/datafusion-variant/spark-compatibility.html#later-spark-releases
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SparkVersion {
    /// Apache Spark 4.2.0
    V4_2,
}

/// Register the Variant type and the Variant SQL functions of one Spark release
///
/// Unlike [`register_all`], this registers no function that `version` lacks,
/// including this crate's own extensions. Session setup is the same as for
/// [`register_all`].
///
/// ```
/// use datafusion::prelude::*;
/// use datafusion_variant::{SparkVersion, register_spark};
///
/// # #[tokio::main]
/// # async fn main() -> datafusion::error::Result<()> {
/// let mut ctx = SessionContext::new();
/// register_spark(&mut ctx, SparkVersion::V4_2)?;
/// # Ok(())
/// # }
/// ```
pub fn register_spark(ctx: &mut SessionContext, version: SparkVersion) -> Result<()> {
    match version {
        SparkVersion::V4_2 => register_spark_4_2(ctx),
    }
}

fn register_spark_4_2(ctx: &mut SessionContext) -> Result<()> {
    {
        let state = ctx.state_ref();
        let mut state = state.write();
        *state = SessionStateBuilder::new_from_existing(state.clone())
            .with_session_id(state.session_id().to_owned())
            .with_type_planner(Arc::new(VariantTypePlanner))
            .build();
        VariantListingTableFactory::register(&mut state);
    }

    variant_display::register(ctx)?;
    ctx.add_analyzer_rule(Arc::new(shredding::VariantShredding));
    ctx.register_table_options_extension(shredding::VariantWriteOptions::default());

    for udf in [
        ScalarUDF::new_from_impl(ParseJsonUdf::default()),
        ScalarUDF::new_from_impl(TryParseJsonUdf::default()),
        ScalarUDF::new_from_impl(VariantToJsonUdf::default()),
        ScalarUDF::new_from_impl(IsVariantNullUdf::default()),
        ScalarUDF::new_from_impl(IsValidVariantUdf::default()),
        ScalarUDF::new_from_impl(SchemaOfVariantUdf::default()),
    ] {
        ctx.register_udf(Arc::new(udf))?;
    }
    ctx.register_udaf(Arc::new(AggregateUDF::new_from_impl(
        SchemaOfVariantAggUdf::default(),
    )))?;
    register_variant_get_functions(ctx)?;
    register_variant_conversion_functions(ctx)?;
    register_variant_explode_functions(ctx)?;
    ctx.register_expr_planner(Arc::new(VariantExprPlanner))
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow::array::AsArray;
    use arrow::datatypes::Int64Type;
    use datafusion::catalog::{Session, TableProvider, TableProviderFactory};
    use datafusion::datasource::provider::DefaultTableFactory;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::logical_expr::CreateExternalTable;

    /// Counts the tables it is asked to create, then defers to the stock factory.
    #[derive(Debug, Default)]
    struct CountingFactory {
        calls: AtomicUsize,
        inner: DefaultTableFactory,
    }

    #[async_trait]
    impl TableProviderFactory for CountingFactory {
        async fn create(
            &self,
            state: &dyn Session,
            cmd: &CreateExternalTable,
        ) -> Result<Arc<dyn TableProvider>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.create(state, cmd).await
        }
    }

    /// Names of the scalar and aggregate functions registered in `ctx`.
    fn function_names(ctx: &SessionContext) -> std::collections::BTreeSet<String> {
        let state = ctx.state();
        state
            .scalar_functions()
            .keys()
            .chain(state.aggregate_functions().keys())
            .cloned()
            .collect()
    }

    #[test]
    fn register_spark_4_2_adds_only_spark_functions() -> Result<()> {
        let builtin = function_names(&SessionContext::new());
        let mut ctx = SessionContext::new();
        register_spark(&mut ctx, SparkVersion::V4_2)?;
        let added: Vec<_> = function_names(&ctx).difference(&builtin).cloned().collect();
        assert_eq!(
            added,
            [
                "is_valid_variant",
                "is_variant_null",
                "parse_json",
                "schema_of_variant",
                "schema_of_variant_agg",
                "to_json",
                "to_variant_object",
                "try_parse_json",
                "try_variant_get",
                "variant_get",
            ]
        );
        Ok(())
    }

    /// A `PARQUET` table factory the session already has is wrapped, not replaced.
    #[tokio::test]
    async fn register_all_wraps_existing_parquet_factory() -> Result<()> {
        let counting = Arc::new(CountingFactory::default());
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_table_factory(String::from("PARQUET"), counting.clone())
            .build();
        let mut ctx = SessionContext::new_with_state(state);
        crate::register_all(&mut ctx)?;

        // One row in each layout.
        let dir = tempfile::tempdir()?;
        let dir = dir.path().display();
        for (file, options) in [
            ("unshredded", ""),
            (
                "shredded",
                r#"OPTIONS ('variant.shredding' '{"event":"STRUCT<service VARCHAR>"}')"#,
            ),
        ] {
            ctx.sql(&format!(
                "COPY (SELECT parse_json('{{\"service\":\"api\"}}') AS event) \
                 TO '{dir}/{file}.parquet' STORED AS PARQUET {options}"
            ))
            .await?
            .collect()
            .await?;
        }

        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION '{dir}/'"
        ))
        .await?;
        assert_eq!(counting.calls.load(Ordering::SeqCst), 1);

        // The Variant adapter is attached: no row of the unshredded file is lost.
        let batches = ctx
            .sql("SELECT count(variant_get(event, '$.service', 'VARCHAR')) FROM t")
            .await?
            .collect()
            .await?;
        assert_eq!(batches[0].column(0).as_primitive::<Int64Type>().value(0), 2);
        Ok(())
    }
}
