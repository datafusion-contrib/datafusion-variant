// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use datafusion::{
    common::{DFSchema, Result, config::ConfigOptions, tree_node::Transformed},
    execution::FunctionRegistry,
    logical_expr::{
        Expr, ExprSchemable, ScalarUDF, expr::ScalarFunction, expr_rewriter::FunctionRewrite, lit,
    },
    prelude::SessionContext,
};

use crate::variant_type::{is_variant, validate_getter_target};
use crate::{TryVariantGetUdf, VariantGetUdf};

/// Registers `variant_get`, `try_variant_get`, and [`VariantGetRewrite`] on `ctx`.
///
/// Captures `ctx`'s current [`ConfigOptions`] so SQL type hints (such as
/// `'BIGINT'` or `'DECIMAL(12,2)'`) follow session type-resolution settings.
/// Register [`VariantExprPlanner`](crate::VariantExprPlanner) as well to enable
/// `:` field access syntax, or call [`register_all`](crate::register_all) /
/// [`register_spark`](crate::register_spark) to install the full Variant setup.
pub fn register_variant_get_functions(ctx: &mut SessionContext) -> Result<()> {
    let config = ctx.copied_config();
    ctx.register_udf(Arc::new(ScalarUDF::new_from_impl(
        VariantGetUdf::new_with_config(config.options()),
    )))?;
    ctx.register_udf(Arc::new(ScalarUDF::new_from_impl(
        TryVariantGetUdf::new_with_config(config.options()),
    )))?;
    ctx.register_function_rewrite(Arc::new(VariantGetRewrite))
}

/// Rewrites `CAST` and `TRY_CAST` from `VARIANT` into typed [`VariantGetUdf`]
/// or [`TryVariantGetUdf`] calls.
///
/// - `CAST(variant_get(v, path) AS T)` and `v:field::T` are combined into a
///   single typed extraction (`TRY_CAST` lowers to [`TryVariantGetUdf`],
///   returning SQL NULL on conversion failure).
/// - Root casts `CAST(v AS T)` (for non-`VARIANT` `T`) extract at path `"$"`.
/// - Already-typed getters retain their intermediate conversion, and identity
///   casts `CAST(v AS VARIANT)` are left untouched.
/// - Nested `VARIANT` targets (such as `ARRAY<VARIANT>` or `STRUCT<a VARIANT>`)
///   raise a planning error.
#[derive(Debug)]
pub struct VariantGetRewrite;

impl FunctionRewrite for VariantGetRewrite {
    fn name(&self) -> &str {
        "VariantGetRewrite"
    }

    fn rewrite(
        &self,
        expr: Expr,
        schema: &DFSchema,
        _config: &ConfigOptions,
    ) -> Result<Transformed<Expr>> {
        let (input, target, safe) = match &expr {
            Expr::Cast(cast) => (&cast.expr, &cast.field, false),
            Expr::TryCast(cast) => (&cast.expr, &cast.field, true),
            _ => return Ok(Transformed::no(expr)),
        };
        let mut input = input.as_ref();
        while let Expr::Alias(alias) = input {
            input = alias.expr.as_ref();
        }
        let args = if let Expr::ScalarFunction(ScalarFunction { func, args }) = input
            && args.len() == 2
            && (func
                .inner()
                .downcast_ref::<VariantGetUdf>()
                .is_some_and(VariantGetUdf::is_untyped)
                || func
                    .inner()
                    .downcast_ref::<TryVariantGetUdf>()
                    .is_some_and(TryVariantGetUdf::is_untyped))
        {
            args.clone()
        } else if !is_variant(target) && is_variant(&input.to_field(schema)?.1) {
            // Convert stored/composed Variants at the root, preserving their
            // input expressions. Identity casts belong to the conversion rewrite.
            vec![input.clone(), lit("$")]
        } else {
            return Ok(Transformed::no(expr));
        };
        validate_getter_target(target)?;
        let func = if safe {
            ScalarUDF::new_from_impl(TryVariantGetUdf::with_target(Arc::clone(target)))
        } else {
            ScalarUDF::new_from_impl(VariantGetUdf::with_target(Arc::clone(target)))
        };
        Ok(Transformed::yes(func.call(args)))
    }
}
