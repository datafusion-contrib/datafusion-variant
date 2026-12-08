// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef};
use datafusion::{
    common::{Result, plan_err},
    logical_expr::planner::TypePlanner,
    sql::sqlparser::ast::DataType as SqlDataType,
};
use parquet_variant_compute::{VariantArrayBuilder, VariantType};

/// Resolves the SQL `VARIANT` type to its Arrow storage field and
/// [`VariantType`] extension metadata.
///
/// Installed automatically by [`register_all`](crate::register_all) and
/// [`register_spark`](crate::register_spark), or selectively via
/// `SessionStateBuilder::with_type_planner`. Pair with
/// [`register_variant_conversion_functions`](crate::register_variant_conversion_functions)
/// to also enable `CAST(... AS VARIANT)`.
///
/// # Limitations
///
/// - Type parameters (such as `VARIANT(10)`) are rejected with a planning error.
/// - Nested `VARIANT` targets (such as `ARRAY<VARIANT>` or `STRUCT<a VARIANT>`)
///   are rejected when used as getter or cast targets.
///
/// ```
/// use std::sync::Arc;
/// use datafusion::execution::SessionStateBuilder;
/// use datafusion::prelude::SessionContext;
/// use datafusion_variant::VariantTypePlanner;
///
/// # #[tokio::main]
/// # async fn main() -> datafusion::error::Result<()> {
/// let state = SessionStateBuilder::new()
///     .with_default_features()
///     .with_type_planner(Arc::new(VariantTypePlanner))
///     .build();
/// let ctx = SessionContext::new_with_state(state);
/// ctx.sql("CREATE TABLE events (event VARIANT)").await?;
/// assert_eq!(ctx.table("events").await?.schema().fields().len(), 1);
/// # Ok(())
/// # }
/// ```
// TODO: reuse upstream SQL VARIANT mapping once available (section 6):
// https://github.com/apache/datafusion/issues/26517
#[derive(Debug, Default)]
pub struct VariantTypePlanner;

impl TypePlanner for VariantTypePlanner {
    fn plan_type_field(&self, sql_type: &SqlDataType) -> Result<Option<FieldRef>> {
        let SqlDataType::Custom(name, parameters) = sql_type else {
            return Ok(None);
        };
        let [part] = name.0.as_slice() else {
            return Ok(None);
        };
        if !part
            .as_ident()
            .is_some_and(|ident| ident.value.eq_ignore_ascii_case("variant"))
        {
            return Ok(None);
        }
        if !parameters.is_empty() {
            return plan_err!("VARIANT does not accept type parameters");
        }
        Ok(Some(Arc::new(variant_field(""))))
    }
}

pub(crate) fn variant_field(name: &str) -> Field {
    VariantArrayBuilder::new(0)
        .build()
        .field(name)
        .with_nullable(true)
}

pub(crate) fn is_variant(field: &Field) -> bool {
    field.has_valid_extension_type::<VariantType>()
}

// The upstream getter handles a top-level Variant through untyped extraction,
// but interprets nested extension fields as ordinary structs.
pub(crate) fn validate_getter_target(field: &Field) -> Result<()> {
    if !is_variant(field) && contains_variant(field) {
        return plan_err!("Nested VARIANT getter targets are not yet supported");
    }
    Ok(())
}

pub(crate) fn contains_variant(field: &Field) -> bool {
    is_variant(field)
        || match field.data_type() {
            DataType::List(child) | DataType::FixedSizeList(child, _) => contains_variant(child),
            DataType::Struct(fields) => fields.iter().any(|child| contains_variant(child)),
            _ => false,
        }
}
