// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use arrow::{
    array::{Array, ArrayRef, new_null_array},
    compute::{CastOptions, concat},
};
use arrow_schema::{DataType, Field, FieldRef, Fields};
use datafusion::{
    common::{config::ConfigOptions, exec_datafusion_err, exec_err, tree_node::Transformed},
    error::{DataFusionError, Result},
    logical_expr::{
        ColumnarValue, Expr, ExpressionPlacement, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
        ScalarUDFImpl, Signature, TypeSignature, Volatility,
        expr::ScalarFunction,
        lit,
        simplify::{ExprSimplifyResult, SimplifyContext},
    },
    scalar::ScalarValue,
};
use datafusion_doc::Documentation;
use datafusion_macros::user_doc;
use parquet_variant::VariantPath;
use parquet_variant_compute::{GetOptions, VariantType, variant_get};

use crate::shared::{
    try_field_as_variant_or_null, try_parse_string_columnar, try_parse_string_scalar,
};
use crate::sql_type::SqlTypeConfig;
use crate::variant_path::{colon_text, concat_variant_paths, parse_variant_path};
use crate::variant_type::validate_getter_target;

fn type_hint_from_scalar(
    field_name: &str,
    scalar: &ScalarValue,
    config: &SqlTypeConfig,
) -> Result<FieldRef> {
    let type_name = match scalar {
        ScalarValue::Utf8(Some(value))
        | ScalarValue::Utf8View(Some(value))
        | ScalarValue::LargeUtf8(Some(value)) => value.as_str(),
        other => {
            return exec_err!(
                "type hint must be a non-null UTF8 literal, got {}",
                other.data_type()
            );
        }
    };

    let field = config.resolve(type_name)?;
    validate_getter_target(&field)?;
    Ok(Arc::new(
        field
            .as_ref()
            .clone()
            .with_name(field_name)
            .with_nullable(true),
    ))
}

fn build_get_options<'a>(
    path: VariantPath<'a>,
    as_type: &Option<FieldRef>,
    cast_options: &CastOptions<'a>,
) -> GetOptions<'a> {
    GetOptions::new_with_path(path)
        .with_as_type(as_type.clone())
        .with_cast_options(cast_options.clone())
}

/// Evaluate a Variant getter using Arrow paths and an explicit cast error policy.
fn invoke_variant_get(
    args: ScalarFunctionArgs,
    cast_options: CastOptions<'_>,
) -> Result<ColumnarValue> {
    let (variant_arg, variant_path) = match args.args.as_slice() {
        [variant_arg, variant_path] | [variant_arg, variant_path, _] => (variant_arg, variant_path),
        _ => return exec_err!("expected 2 or 3 arguments"),
    };

    let [variant_field, path_field, ..] = args.arg_fields.as_slice() else {
        return exec_err!("expected 2 or 3 arguments");
    };

    try_field_as_variant_or_null(variant_field.as_ref())?;
    if !(path_field.data_type().is_string() || path_field.data_type() == &DataType::Null) {
        return exec_err!(
            "expected string path argument, got {}",
            path_field.data_type()
        );
    }

    // Type hints are resolved during planning. Both explicit casts and string
    // hints use this same field; execution never reparses a type name.
    // Request the planned Variant output explicitly too, so Arrow can produce
    // its canonical storage schema instead of retaining shredded child types.
    let type_field = Some(Arc::clone(&args.return_field));
    // A SQL NULL path returns SQL NULL, as in Spark.
    let null_rows = |len| new_null_array(args.return_field.data_type(), len);

    // Like Spark, an untyped NULL input or path returns SQL NULL without checking the path.
    if variant_field.data_type() == &DataType::Null || path_field.data_type() == &DataType::Null {
        // Build the array here: DataFusion expands a NULL struct scalar row by row.
        return Ok(match (variant_arg, variant_path) {
            (ColumnarValue::Scalar(_), ColumnarValue::Scalar(_)) => {
                ColumnarValue::Scalar(ScalarValue::try_new_null(args.return_field.data_type())?)
            }
            _ => ColumnarValue::Array(null_rows(args.number_rows)),
        });
    }

    let out = match (variant_arg, variant_path) {
        (ColumnarValue::Array(variant_array), ColumnarValue::Scalar(variant_path)) => {
            let Some(variant_path) = try_parse_string_scalar(variant_path)? else {
                return Ok(ColumnarValue::Array(null_rows(variant_array.len())));
            };

            let res = variant_get(
                variant_array,
                build_get_options(
                    parse_variant_path(variant_path, true)?,
                    &type_field,
                    &cast_options,
                ),
            )?;

            ColumnarValue::Array(res)
        }
        (ColumnarValue::Scalar(scalar_variant), ColumnarValue::Scalar(variant_path)) => {
            let ScalarValue::Struct(variant_array) = scalar_variant else {
                return exec_err!("expected struct array");
            };

            let variant_array = Arc::clone(variant_array) as ArrayRef;

            let Some(variant_path) = try_parse_string_scalar(variant_path)? else {
                return Ok(ColumnarValue::Scalar(ScalarValue::try_new_null(
                    args.return_field.data_type(),
                )?));
            };

            let res = variant_get(
                &variant_array,
                build_get_options(
                    parse_variant_path(variant_path, true)?,
                    &type_field,
                    &cast_options,
                ),
            )?;

            let scalar = ScalarValue::try_from_array(res.as_ref(), 0)?;
            ColumnarValue::Scalar(scalar)
        }
        (ColumnarValue::Array(variant_array), ColumnarValue::Array(variant_paths)) => {
            if variant_array.len() != variant_paths.len() {
                return exec_err!("expected variant_array and variant paths to be of same length");
            }

            let variant_paths = try_parse_string_columnar(variant_paths)?;
            if variant_paths.is_empty() {
                return Ok(ColumnarValue::Array(arrow::array::new_empty_array(
                    args.return_field.data_type(),
                )));
            }

            let mut out = Vec::with_capacity(variant_array.len());

            for (i, path) in variant_paths.iter().enumerate() {
                let Some(path) = path else {
                    out.push(null_rows(1));
                    continue;
                };
                // Preserve SQL validity and shredded storage when selecting a row.
                let arr = variant_array.slice(i, 1);

                let res = variant_get(
                    &arr,
                    build_get_options(parse_variant_path(path, true)?, &type_field, &cast_options),
                )?;

                out.push(res);
            }

            let out_refs: Vec<&dyn Array> = out.iter().map(|a| a.as_ref()).collect();
            ColumnarValue::Array(concat(&out_refs)?)
        }
        (ColumnarValue::Scalar(scalar_variant), ColumnarValue::Array(variant_paths)) => {
            let ScalarValue::Struct(variant_array) = scalar_variant else {
                return exec_err!("expected struct array");
            };

            let variant_array = Arc::clone(variant_array) as ArrayRef;
            let variant_paths = try_parse_string_columnar(variant_paths)?;
            if variant_paths.is_empty() {
                return Ok(ColumnarValue::Array(arrow::array::new_empty_array(
                    args.return_field.data_type(),
                )));
            }

            let mut out = Vec::with_capacity(variant_paths.len());

            for path in variant_paths {
                let Some(path) = path else {
                    out.push(null_rows(1));
                    continue;
                };
                let res = variant_get(
                    &variant_array,
                    build_get_options(parse_variant_path(path, true)?, &type_field, &cast_options),
                )?;

                out.push(res);
            }

            let out_refs: Vec<&dyn Array> = out.iter().map(|a| a.as_ref()).collect();
            ColumnarValue::Array(concat(&out_refs)?)
        }
    };

    Ok(out)
}

fn return_field_for_variant_get(
    name: &str,
    args: ReturnFieldArgs,
    config: &SqlTypeConfig,
) -> Result<Arc<Field>> {
    if let Some(maybe_scalar) = args.scalar_arguments.get(2) {
        let scalar = maybe_scalar.ok_or_else(|| {
            exec_datafusion_err!("type hint argument to {name} must be a literal")
        })?;
        return type_hint_from_scalar(name, scalar, config);
    }

    // Request canonical Variant storage explicitly, matching Arrow 60 output.
    let data_type = DataType::Struct(Fields::from(vec![
        Field::new("metadata", DataType::BinaryView, false),
        Field::new("value", DataType::BinaryView, false),
    ]));
    Ok(Arc::new(
        Field::new(name, data_type, true).with_extension_type(VariantType),
    ))
}

/// Extracts the path expression as a literal string, if possible.
///
/// A SQL NULL path is not a path: the getter returns SQL NULL for it.
fn literal_path(expr: &Expr) -> Option<&str> {
    let Expr::Literal(value, _) = expr else {
        return None;
    };
    value.try_as_str()?
}

/// Collapse nested `variant_get` or `try_variant_get` calls into a single
/// call with a combined path.
///
/// Takes the arguments of the outer call and returns its new arguments, or the
/// original arguments if the calls can not be collapsed. Returns an error if
/// either literal path is invalid.
///
/// # Background
///
/// A single call is more efficient as it can read shredded columns directly,
/// whereas the nested form rebuilds an intermediate Variant for every row.
///
/// For example, this function chain
///
/// ```sql
/// variant_get(variant_get(v, '$.a'), '$.b')
/// ```
///
/// is rewritten to
///
/// ```sql
/// variant_get(v, '$.a.b')
/// ```
///
/// This is common in practice as `:` syntax such as `v:a:b[0]` is initially
/// planned as `variant_get` calls.
fn collapse_nested_getters(mut args: Vec<Expr>) -> Result<Transformed<Vec<Expr>>> {
    let combined = (|| -> Result<Option<(Expr, String)>> {
        let Some(Expr::ScalarFunction(ScalarFunction { func, args: inner })) = args.first() else {
            return Ok(None);
        };

        // Can only combine the path access when the inner
        // function returns a variant (aka is_untyped).
        let is_untyped = func
            .inner()
            .downcast_ref::<VariantGetUdf>()
            .is_some_and(VariantGetUdf::is_untyped)
            || func
                .inner()
                .downcast_ref::<TryVariantGetUdf>()
                .is_some_and(TryVariantGetUdf::is_untyped);
        let [input, inner_path] = inner.as_slice() else {
            return Ok(None);
        };
        if !is_untyped {
            return Ok(None);
        }
        let (Some(inner_path), Some(outer_path)) =
            (literal_path(inner_path), args.get(1).and_then(literal_path))
        else {
            return Ok(None);
        };
        let path = concat_variant_paths(inner_path, outer_path)?;
        Ok(Some((input.clone(), path)))
    })();

    let Some((input, path)) = combined? else {
        return Ok(Transformed::no(args));
    };
    args[0] = input;
    args[1] = lit(path);
    Ok(Transformed::yes(args))
}

/// Shared [`ScalarUDFImpl::simplify`] for `variant_get` and `try_variant_get`.
///
/// `simplify` only has
/// `&self`, so `getter` is cloned to build the new call, but only on a rewrite.
fn simplify_getter<T>(getter: &T, args: Vec<Expr>) -> Result<ExprSimplifyResult>
where
    T: ScalarUDFImpl + Clone + 'static,
{
    let args = collapse_nested_getters(args)?;
    if !args.transformed {
        return Ok(ExprSimplifyResult::Original(args.data));
    }
    // Only have `&self`, so must clone `getter`, but only on a rewrite.

    let getter = ScalarUDF::new_from_impl(getter.clone());
    Ok(ExprSimplifyResult::Simplified(getter.call(args.data)))
}

/// Controls how `variant_get` and `try_variant_get` are pushed into the scan.
///
/// In the example below, without additional placement information,
/// `try_variant_get` is evaluated in the `AggregateExec`, requiring the entire
/// Variant column to be read and reconstructed by the scan:
///
/// ```text
/// AggregateExec: aggr=[sum(try_variant_get(t.v, $.x, BIGINT))]
///   FilterExec: id@0 != 3, projection=[v@1]
///     DataSourceExec: projection=[id, v]  <-- reads the entire variant column
/// ```
///
/// With [`ExpressionPlacement::MoveTowardsLeafNodes`], `try_variant_get` is
/// pushed down, out of the `AggregateExec` into the scan itself (where the
/// source can then read only that field):
///
/// ```text
/// AggregateExec: aggr=[sum(__t)]
///   FilterExec: id@1 != 3, projection=[__t@0]
///     DataSourceExec: projection=[try_variant_get(v@1, $.x, BIGINT) as __t, id]   <-- getter is in the scan
/// ```
///
/// By pushing the getter into the scan, the Parquet reader can potentially
/// optimize reading shredded inputs by reading only the columns needed for the
/// getter, tracked by <https://github.com/apache/datafusion/issues/27588>
///
/// # Notes
///
/// Since the getter is evaluated *before* the `FilterExec`, potentially on
/// rows the filter removes, only getters that never error may be pushed down.
/// Pushing additional functions is tracked by
/// <https://github.com/datafusion-contrib/datafusion-variant/issues/199>
fn getter_placement(args: &[ExpressionPlacement]) -> ExpressionPlacement {
    let Some((input, rest)) = args.split_first() else {
        return ExpressionPlacement::KeepInPlace;
    };
    let input_is_pushable = matches!(
        input,
        ExpressionPlacement::Column | ExpressionPlacement::MoveTowardsLeafNodes
    );
    let rest_are_literals = rest.iter().all(|p| *p == ExpressionPlacement::Literal);
    if input_is_pushable && rest_are_literals {
        ExpressionPlacement::MoveTowardsLeafNodes
    } else {
        ExpressionPlacement::KeepInPlace
    }
}

/// Extracts a Variant value, returning an error for failed result-type conversions.
///
/// `variant_get(value, path[, type])` accepts a SQL type string literal, such as
/// `BIGINT` or `DECIMAL(12,2)`. Use [`crate::register_variant_get_functions`] to
/// register with session settings and enable explicit casts of getters.
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Extracts the value at a path and optionally converts it to a SQL type.
Without a type hint, returns Variant. SQL NULL input, a SQL NULL path, and missing paths return SQL NULL.
Variant null remains a Variant null for Variant output and becomes SQL NULL for typed output.
Invalid paths, invalid type hints, and failed conversions raise errors.

Type names follow DataFusion SQL semantics, including session settings. For example,
`INT8` means BIGINT; Arrow type names such as `Int64` are not accepted.
Nested Variant target types are not supported.

Register with `register_variant_get_functions` to enable SQL casts of getters.
Also register `VariantExprPlanner` for `:` field access. A cast of an untyped
getter or colon access performs the same conversion as an explicit type hint.
Casts of already typed getters retain the intermediate conversion. The registration
helper follows session type settings, including `SET` / `RESET`. Use `VARIANT` as the
type hint or cast target to retain a Variant result.",
    syntax_example = "variant_get(value, path[, type])",
    alternative_syntax = "CAST(variant_get(value, path) AS type)",
    alternative_syntax = "value:field",
    alternative_syntax = "value:field::type",
    sql_example = r#"```sql
> SELECT variant_get(parse_json('{"a":1}'), '$.a', 'BIGINT') AS value;
+-------+
| value |
+-------+
| 1     |
+-------+
> SELECT variant_get(parse_json('{"a":1}'), '$.b', 'BIGINT') IS NULL AS missing;
+---------+
| missing |
+---------+
| true    |
+---------+
> SELECT to_json(variant_get(parse_json('[1,"hello"]'), '$[1]')) AS json;
+---------+
| json    |
+---------+
| "hello" |
+---------+
> WITH input AS (SELECT parse_json('{"price":12.5}') AS v)
  SELECT variant_get(v, '$.price', 'DECIMAL(12,2)') AS type_hint,
         CAST(variant_get(v, '$.price') AS DECIMAL(12,2)) AS sql_cast,
         v:price::DECIMAL(12,2) AS colon_cast
  FROM input;
+-----------+----------+------------+
| type_hint | sql_cast | colon_cast |
+-----------+----------+------------+
| 12.50     | 12.50    | 12.50      |
+-----------+----------+------------+
```"#,
    argument(name = "value", description = "Variant expression to extract from."),
    argument(
        name = "path",
        description = "String expression starting with `$`, such as `$.a.b[0]`. See [Variant paths](paths.md)."
    ),
    argument(
        name = "type",
        description = "Optional non-null SQL type string literal, such as `BIGINT`, `DECIMAL(12,2)`, or `ARRAY<INT>`. Defaults to `VARIANT`."
    ),
    related_udf(name = "try_variant_get"),
    related_udf(name = "is_variant_null")
)]
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct VariantGetUdf {
    signature: Signature,
    config: SqlTypeConfig,
    target: Option<FieldRef>,
}

impl Default for VariantGetUdf {
    fn default() -> Self {
        Self::new_with_config(&ConfigOptions::default())
    }
}

impl VariantGetUdf {
    /// Create a getter using the session's SQL type-resolution settings.
    pub fn new_with_config(config: &ConfigOptions) -> Self {
        Self {
            config: config.into(),
            target: None,
            signature: Signature::new(
                TypeSignature::OneOf(vec![TypeSignature::Any(2), TypeSignature::Any(3)]),
                Volatility::Immutable,
            ),
        }
    }

    pub(crate) fn with_target(target: FieldRef) -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
            target: Some(Arc::new(target.as_ref().clone().with_nullable(true))),
            ..Self::default()
        }
    }

    /// Returns true if this function returns a Variant (aka
    /// does not convert the result into another type)
    pub(crate) fn is_untyped(&self) -> bool {
        self.target.is_none()
    }
}

impl ScalarUDFImpl for VariantGetUdf {
    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn name(&self) -> &str {
        "variant_get"
    }

    // Name columns after the `:` syntax, as `get_field` names `s[a]`.
    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        if let [base, path] = args
            && let Some(path) = literal_path(path)
            && let Some(text) = colon_text(path)
        {
            return Ok(format!("{}:{text}", base.schema_name()));
        }
        // DataFusion's default name, whose helper is crate-private.
        let args: Vec<_> = args.iter().map(|e| e.schema_name().to_string()).collect();
        Ok(format!("{}({})", self.name(), args.join(",")))
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[arrow_schema::DataType]) -> Result<arrow_schema::DataType> {
        Err(DataFusionError::Internal(
            "implemented return_field_from_args instead".into(),
        ))
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let mut updated = Self::new_with_config(config);
        updated.target = self.target.clone();
        updated.signature = self.signature.clone();
        Some(ScalarUDF::new_from_impl(updated))
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<Arc<Field>> {
        if let Some(target) = &self.target {
            return Ok(Arc::clone(target));
        }
        return_field_for_variant_get(self.name(), args, &self.config)
    }

    fn simplify(&self, args: Vec<Expr>, _info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        simplify_getter(self, args)
    }

    fn placement(&self, args: &[ExpressionPlacement]) -> ExpressionPlacement {
        // A conversion (type hint or cast target) errors on a value that does
        // not convert, so `variant_get` with a conversion can't be pushed down:
        // below a filter it would error on rows the filter removes. For example
        // this query must not fail when only the row with `id = 3` has an `x`
        // that is not a BIGINT:
        //
        //   SELECT sum(variant_get(v, '$.x', 'BIGINT')) FROM t WHERE id != 3
        //
        // Pushing down the typed form is tracked in
        // https://github.com/datafusion-contrib/datafusion-variant/issues/199
        if !self.is_untyped() || args.len() != 2 {
            return ExpressionPlacement::KeepInPlace;
        }
        getter_placement(args)
    }

    fn invoke_with_args(
        &self,
        args: datafusion::logical_expr::ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        invoke_variant_get(
            args,
            CastOptions {
                safe: false,
                ..Default::default()
            },
        )
    }
}

/// Extracts a Variant value, returning NULL for failed result-type conversions.
/// Invalid paths and type hints still return errors.
///
/// `try_variant_get(value, path[, type])` accepts the same SQL type strings as
/// [`VariantGetUdf`].
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Extracts the value at a path and optionally converts it to a SQL type,
returning SQL NULL when the result-type conversion fails. Uses the same paths, type
hints, and null handling as `variant_get`. Without a type hint, returns Variant.
Invalid paths and invalid type hints still raise errors.

Register with `register_variant_get_functions` to enable `TRY_CAST` of getters.
Also register `VariantExprPlanner` for `:` field access. `TRY_CAST` of an untyped
getter or colon access uses the same conversion policy as `try_variant_get`.",
    syntax_example = "try_variant_get(value, path[, type])",
    alternative_syntax = "TRY_CAST(variant_get(value, path) AS type)",
    alternative_syntax = "TRY_CAST(value:field AS type)",
    sql_example = r#"```sql
> SELECT try_variant_get(parse_json('{"a":1}'), '$.a', 'BIGINT') AS value;
+-------+
| value |
+-------+
| 1     |
+-------+
> SELECT try_variant_get(parse_json('[1,"hello"]'), '$[1]', 'BIGINT') IS NULL AS failed_cast;
+-------------+
| failed_cast |
+-------------+
| true        |
+-------------+
> WITH input AS (SELECT parse_json('{"price":"invalid"}') AS v)
  SELECT try_variant_get(v, '$.price', 'DECIMAL(12,2)') IS NULL AS type_hint,
         TRY_CAST(variant_get(v, '$.price') AS DECIMAL(12,2)) IS NULL AS sql_cast,
         TRY_CAST(v:price AS DECIMAL(12,2)) IS NULL AS colon_cast
  FROM input;
+-----------+----------+------------+
| type_hint | sql_cast | colon_cast |
+-----------+----------+------------+
| true      | true     | true       |
+-----------+----------+------------+
```"#,
    argument(name = "value", description = "Variant expression to extract from."),
    argument(
        name = "path",
        description = "String expression starting with `$`, such as `$.a.b[0]`. See [Variant paths](paths.md)."
    ),
    argument(
        name = "type",
        description = "Optional non-null SQL type string literal. Defaults to `VARIANT`; accepts the same types as `variant_get`."
    ),
    related_udf(name = "variant_get"),
    related_udf(name = "is_variant_null")
)]
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct TryVariantGetUdf {
    signature: Signature,
    config: SqlTypeConfig,
    target: Option<FieldRef>,
}

impl Default for TryVariantGetUdf {
    fn default() -> Self {
        Self::new_with_config(&ConfigOptions::default())
    }
}

impl TryVariantGetUdf {
    /// Create a getter using the session's SQL type-resolution settings.
    pub fn new_with_config(config: &ConfigOptions) -> Self {
        Self {
            config: config.into(),
            target: None,
            signature: Signature::new(
                TypeSignature::OneOf(vec![TypeSignature::Any(2), TypeSignature::Any(3)]),
                Volatility::Immutable,
            ),
        }
    }

    pub(crate) fn with_target(target: FieldRef) -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
            target: Some(Arc::new(target.as_ref().clone().with_nullable(true))),
            ..Self::default()
        }
    }

    pub(crate) fn is_untyped(&self) -> bool {
        self.target.is_none()
    }
}

impl ScalarUDFImpl for TryVariantGetUdf {
    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn name(&self) -> &str {
        "try_variant_get"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[arrow_schema::DataType]) -> Result<arrow_schema::DataType> {
        Err(DataFusionError::Internal(
            "implemented return_field_from_args instead".into(),
        ))
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let mut updated = Self::new_with_config(config);
        updated.target = self.target.clone();
        updated.signature = self.signature.clone();
        Some(ScalarUDF::new_from_impl(updated))
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<Arc<Field>> {
        if let Some(target) = &self.target {
            return Ok(Arc::clone(target));
        }
        return_field_for_variant_get(self.name(), args, &self.config)
    }

    fn simplify(&self, args: Vec<Expr>, _info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        simplify_getter(self, args)
    }

    fn placement(&self, args: &[ExpressionPlacement]) -> ExpressionPlacement {
        // `try_variant_get` returns NULL rather than erroring on a value that
        // does not convert, so it can always be pushed down below filters.
        getter_placement(args)
    }

    fn invoke_with_args(
        &self,
        args: datafusion::logical_expr::ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        invoke_variant_get(
            args,
            CastOptions {
                safe: true,
                ..Default::default()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{
        standard_variant_get_arg_fields, variant_array_from_json_rows, variant_scalar_from_json,
    };
    use arrow::array::{Array, BinaryViewArray, Int64Array};
    use arrow_schema::Field;
    use datafusion::logical_expr::{ReturnFieldArgs, ScalarFunctionArgs};
    use parquet_variant::Variant;

    fn standard_arg_fields(with_type_hint: bool) -> Vec<FieldRef> {
        let mut fields = standard_variant_get_arg_fields();
        if with_type_hint {
            fields.push(Arc::new(Field::new("type", DataType::Utf8, true)));
        }
        fields
    }

    fn get_return_field(
        udf: &dyn ScalarUDFImpl,
        arg_fields: &[FieldRef],
        type_hint_value: Option<&ScalarValue>,
    ) -> FieldRef {
        let scalar_arguments: Vec<Option<&ScalarValue>> = if let Some(hint) = type_hint_value {
            vec![None, None, Some(hint)]
        } else {
            vec![]
        };

        udf.return_field_from_args(ReturnFieldArgs {
            arg_fields,
            scalar_arguments: &scalar_arguments,
        })
        .unwrap()
    }

    fn build_scalar_function_args(
        variant_input: ColumnarValue,
        path: &str,
        arg_fields: Vec<FieldRef>,
        return_field: FieldRef,
        type_hint: Option<ScalarValue>,
    ) -> ScalarFunctionArgs {
        let mut args = vec![
            variant_input,
            ColumnarValue::Scalar(ScalarValue::Utf8(Some(path.to_string()))),
        ];
        if let Some(hint) = type_hint {
            args.push(ColumnarValue::Scalar(hint));
        }

        ScalarFunctionArgs {
            args,
            return_field,
            arg_fields,
            number_rows: Default::default(),
            config_options: Default::default(),
        }
    }

    #[test]
    fn test_get_variant_scalar() {
        let variant_input = variant_scalar_from_json(serde_json::json!({
            "name": "norm",
            "age": 50,
            "list": [false, true, ()]
        }));

        let udf = VariantGetUdf::default();
        let arg_fields = standard_arg_fields(false);
        let return_field = get_return_field(&udf, &arg_fields, None);

        let args = build_scalar_function_args(
            ColumnarValue::Scalar(variant_input),
            "$.name",
            arg_fields,
            return_field,
            None,
        );

        let result = udf.invoke_with_args(args).unwrap();

        let ColumnarValue::Scalar(ScalarValue::Struct(struct_arr)) = result else {
            panic!("expected ScalarValue struct");
        };

        assert_eq!(struct_arr.len(), 1);

        let metadata_arr = struct_arr
            .column(0)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();
        let value_arr = struct_arr
            .column(1)
            .as_any()
            .downcast_ref::<BinaryViewArray>()
            .unwrap();

        let metadata = metadata_arr.value(0);
        let value = value_arr.value(0);
        let v = Variant::try_new(metadata, value).unwrap();

        assert_eq!(v, Variant::from("norm"))
    }

    #[test]
    fn test_return_field_with_type_hint() {
        let udf = VariantGetUdf::default();
        let arg_fields = standard_arg_fields(true);
        let type_hint = ScalarValue::Utf8(Some("BIGINT".to_string()));
        let return_field = get_return_field(&udf, &arg_fields, Some(&type_hint));

        assert_eq!(return_field.data_type(), &DataType::Int64);
    }

    #[test]
    fn test_get_variant_scalar_with_type_hint() {
        let variant_input = variant_scalar_from_json(serde_json::json!({
            "name": "norm",
            "age": 50,
        }));

        let udf = VariantGetUdf::default();
        let arg_fields = standard_arg_fields(true);
        let type_hint = ScalarValue::Utf8(Some("BIGINT".to_string()));
        let return_field = get_return_field(&udf, &arg_fields, Some(&type_hint));

        let args = build_scalar_function_args(
            ColumnarValue::Scalar(variant_input),
            "$.age",
            arg_fields,
            return_field,
            Some(type_hint),
        );

        let result = udf.invoke_with_args(args).unwrap();

        let ColumnarValue::Scalar(ScalarValue::Int64(Some(value))) = result else {
            panic!("expected ScalarValue Int64");
        };

        assert_eq!(value, 50);
    }

    #[test]
    fn test_get_variant_array_with_type_hint() {
        let json_rows = vec![
            serde_json::json!({ "age": 50 }),
            serde_json::json!({ "age": 60 }),
        ];

        let variant_array = variant_array_from_json_rows(&json_rows);

        let udf = VariantGetUdf::default();
        let arg_fields = standard_arg_fields(true);
        let type_hint = ScalarValue::Utf8(Some("BIGINT".to_string()));
        let return_field = get_return_field(&udf, &arg_fields, Some(&type_hint));

        let args = build_scalar_function_args(
            ColumnarValue::Array(variant_array),
            "$.age",
            arg_fields,
            return_field,
            Some(type_hint),
        );

        let result = udf.invoke_with_args(args).unwrap();

        let ColumnarValue::Array(array) = result else {
            panic!("expected array output");
        };

        let values = array.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(values.len(), 2);
        assert_eq!(values.value(0), 50);
        assert_eq!(values.value(1), 60);
    }
}

#[cfg(test)]
mod empty_paths_regression {
    use super::*;
    use crate::shared::build_variant_array_from_json;
    use arrow::array::StringViewArray;

    fn check(scalar_input: bool, try_get: bool) {
        let sample = build_variant_array_from_json(&serde_json::json!({"a": 1}));
        let array: ArrayRef = Arc::new(sample.into_inner());
        let field = Arc::new(
            Field::new("v", array.data_type().clone(), true).with_extension_type(VariantType),
        );
        let value = if scalar_input {
            ColumnarValue::Scalar(ScalarValue::try_from_array(&array, 0).unwrap())
        } else {
            ColumnarValue::Array(array.slice(0, 0))
        };
        let args = ScalarFunctionArgs {
            args: vec![
                value,
                ColumnarValue::Array(Arc::new(StringViewArray::from_iter_values(
                    std::iter::empty::<&str>(),
                ))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("BIGINT".into()))),
            ],
            arg_fields: vec![
                field,
                Arc::new(Field::new("path", DataType::Utf8View, true)),
                Arc::new(Field::new("type", DataType::Utf8, false)),
            ],
            return_field: Arc::new(Field::new("result", DataType::Int64, true)),
            number_rows: 0,
            config_options: Default::default(),
        };
        let output = if try_get {
            TryVariantGetUdf::default().invoke_with_args(args)
        } else {
            VariantGetUdf::default().invoke_with_args(args)
        }
        .expect("empty path batches must return an empty array");
        let ColumnarValue::Array(output) = output else {
            panic!("expected array")
        };
        assert_eq!(output.len(), 0);
        assert_eq!(output.data_type(), &DataType::Int64);
    }

    #[test]
    fn getter_array() {
        check(false, false);
    }

    #[test]
    fn getter_scalar() {
        check(true, false);
    }

    #[test]
    fn try_getter_array() {
        check(false, true);
    }

    #[test]
    fn try_getter_scalar() {
        check(true, true);
    }

    #[test]
    fn empty_null_array_returns_empty_typed_array() {
        use crate::variant_type::variant_field;
        use arrow::array::NullArray;

        for try_get in [false, true] {
            for return_field in [
                Field::new("result", DataType::Int64, true),
                variant_field("result"),
            ] {
                let expected_type = return_field.data_type().clone();
                let args = ScalarFunctionArgs {
                    args: vec![
                        ColumnarValue::Array(Arc::new(NullArray::new(0))),
                        ColumnarValue::Scalar(ScalarValue::Utf8(Some("$.a".into()))),
                    ],
                    arg_fields: vec![
                        Arc::new(Field::new("v", DataType::Null, true)),
                        Arc::new(Field::new("path", DataType::Utf8, false)),
                    ],
                    return_field: Arc::new(return_field),
                    number_rows: 0,
                    config_options: Default::default(),
                };
                let output = if try_get {
                    TryVariantGetUdf::default().invoke_with_args(args)
                } else {
                    VariantGetUdf::default().invoke_with_args(args)
                }
                .unwrap();
                let ColumnarValue::Array(output) = output else {
                    panic!("expected array");
                };
                assert_eq!(output.len(), 0);
                assert_eq!(output.data_type(), &expected_type);
            }
        }
    }
}
