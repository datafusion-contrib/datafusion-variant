// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::{
    common::{DFSchema, ScalarValue},
    error::DataFusionError,
    logical_expr::{
        ScalarUDF,
        expr::ScalarFunction,
        planner::{ExprPlanner, PlannerResult, RawBinaryExpr},
    },
    prelude::Expr,
    sql::sqlparser::ast::BinaryOperator,
};

use crate::VariantGetUdf;
use crate::variant_path::colon_path;

/// Custom [`ExprPlanner`] that rewrites Spark-style `:` field access into
/// untyped [`VariantGetUdf`] calls.
///
/// For example, `event:service` is planned as `variant_get(event, '$.service')`.
/// Pair with [`register_variant_get_functions`](crate::register_variant_get_functions)
/// (or [`register_all`](crate::register_all) / [`register_spark`](crate::register_spark))
/// so trailing casts such as `event:status::BIGINT` are lowered into typed
/// getters by [`VariantGetRewrite`](crate::VariantGetRewrite).
///
/// # Limitations
///
/// - Backtick-quoted identifiers after `:` (such as ``v:`a b` ``) are not
///   supported and return SQL NULL; use bracket quoting (`v:['a b']`) or
///   `variant_get(v, '$["a b"]')` instead.
/// - Arithmetic with a right-hand `:` expression requires parentheses, e.g.
///   `v:a::BIGINT + (v:b::BIGINT)`. See the [Spark compatibility guide] for
///   details.
///
/// ```
/// use std::sync::Arc;
/// use arrow::array::AsArray;
/// use arrow::datatypes::Int64Type;
/// use datafusion::execution::FunctionRegistry;
/// use datafusion::logical_expr::ScalarUDF;
/// use datafusion::prelude::SessionContext;
/// use datafusion_variant::{
///     ParseJsonUdf, VariantExprPlanner, register_variant_get_functions,
/// };
///
/// # #[tokio::main]
/// # async fn main() -> datafusion::error::Result<()> {
/// let mut ctx = SessionContext::new();
/// ctx.register_udf(ScalarUDF::new_from_impl(ParseJsonUdf::default()));
/// register_variant_get_functions(&mut ctx)?;
/// ctx.register_expr_planner(Arc::new(VariantExprPlanner))?;
///
/// let batches = ctx
///     .sql(r#"SELECT parse_json('{"status":200}'):status::BIGINT"#)
///     .await?
///     .collect()
///     .await?;
/// assert_eq!(batches[0].column(0).as_primitive::<Int64Type>().value(0), 200);
/// # Ok(())
/// # }
/// ```
///
/// [Spark compatibility guide]: https://datafusion-contrib.github.io/datafusion-variant/spark-compatibility.html#field-access-and-casts
#[derive(Debug)]
pub struct VariantExprPlanner;

impl ExprPlanner for VariantExprPlanner {
    fn plan_binary_op(
        &self,
        expr: RawBinaryExpr,
        _schema: &DFSchema,
    ) -> Result<PlannerResult<RawBinaryExpr>, DataFusionError> {
        match &expr.op {
            BinaryOperator::Custom(s) if s == ":" => {
                let mut path = expr.right;
                if let Expr::Literal(value, _) = &mut path
                    && let Some(Some(text)) = value.try_as_str()
                {
                    *value = ScalarValue::Utf8(Some(colon_path(text)));
                }
                Ok(PlannerResult::Planned(Expr::ScalarFunction(
                    ScalarFunction::new_udf(
                        Arc::new(ScalarUDF::new_from_impl(VariantGetUdf::default())),
                        vec![expr.left, path],
                    ),
                )))
            }
            _ => Ok(PlannerResult::Original(expr)),
        }
    }
}
