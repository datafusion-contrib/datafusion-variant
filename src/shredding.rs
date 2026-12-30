// SPDX-License-Identifier: Apache-2.0

//! Explicit Variant storage layouts for Parquet COPY statements.

use std::{any::Any, borrow::Cow, collections::BTreeMap, sync::Arc};

use arrow::array::new_empty_array;
use arrow_schema::{DataType, FieldRef};
use datafusion::{
    common::{
        Column, Result,
        config::{ConfigEntry, ConfigExtension, ConfigOptions, ExtensionOptions},
        internal_err, plan_datafusion_err, plan_err,
        tree_node::{Transformed, TransformedResult},
        utils::take_function_args,
    },
    functions::utils::make_scalar_function,
    logical_expr::{
        ColumnarValue, Expr, LogicalPlan, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
        ScalarUDFImpl, Signature, Volatility, logical_plan::builder::project,
    },
    optimizer::AnalyzerRule,
};
use parquet_variant_compute::{VariantArray, shred_variant, unshred_variant};

use crate::{
    sql_type::SqlTypeConfig,
    variant_type::{contains_variant, is_variant},
};

const SHREDDING_OPTION: &str = "variant.shredding";

/// Extension for processing the `variant.shredding` COPY option.
///
/// For example:
/// ```sql
/// COPY events TO 'events.parquet' STORED AS PARQUET
/// OPTIONS ('variant.shredding' '{"event": "STRUCT<service VARCHAR, status BIGINT>"}');
/// ```
///
/// The value is a JSON object with:
/// 1. keys that are names of top-level `VARIANT` columns in the input schema
/// 2. values that are SQL types describing the desired shredding layout for each column
///
/// See the [shredding guide] for more details.
///
/// [shredding guide]: https://github.com/datafusion-contrib/datafusion-variant/blob/main/docs/shredding.md
#[derive(Debug, Clone, Default)]
pub(crate) struct VariantWriteOptions {
    shredding: Option<String>,
}

impl ConfigExtension for VariantWriteOptions {
    const PREFIX: &'static str = "variant";
}

impl ExtensionOptions for VariantWriteOptions {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn cloned(&self) -> Box<dyn ExtensionOptions> {
        Box::new(self.clone())
    }

    fn set(&mut self, key: &str, value: &str) -> Result<()> {
        if key != SHREDDING_OPTION {
            return plan_err!("Unknown Variant write option '{key}'");
        }
        self.shredding = Some(value.to_owned());
        Ok(())
    }

    fn entries(&self) -> Vec<ConfigEntry> {
        vec![ConfigEntry {
            key: SHREDDING_OPTION.to_owned(),
            value: self.shredding.clone(),
            description: "JSON map from COPY output columns to Variant shredding SQL types",
        }]
    }
}

/// Analyzer rule that interprets Variant shredding in the COPY statement and
/// rewrites the plan to project the shredded columns before writing to Parquet.
///
/// See the [shredding guide] for more details.
///
/// [shredding guide]: https://github.com/datafusion-contrib/datafusion-variant/blob/main/docs/shredding.md
#[derive(Debug)]
pub(crate) struct VariantShredding;

impl AnalyzerRule for VariantShredding {
    fn name(&self) -> &str {
        "variant_shredding"
    }

    fn analyze(&self, plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|mut plan| {
            let LogicalPlan::Copy(copy) = &mut plan else {
                return Ok(Transformed::no(plan));
            };
            let Some(option) = copy.options.remove(SHREDDING_OPTION) else {
                return Ok(Transformed::no(plan));
            };
            if !copy.file_type.get_ext().eq_ignore_ascii_case("parquet") {
                return plan_err!("SHREDDING is only supported for COPY to Parquet");
            }
            let layouts = parse_shredding_layouts(&option)?;
            let schema = copy.input.schema();
            let type_config = SqlTypeConfig::from(config);
            let mut expressions: Vec<_> = schema.columns().into_iter().map(Expr::Column).collect();
            for (name, sql_type) in layouts {
                // Resolve an unqualified name first so ambiguous output names are rejected.
                let field = schema.field_with_unqualified_name(&name)?;
                let index = schema.index_of_column(&Column::from_name(&name))?;
                if copy.partition_by.contains(&name) {
                    return plan_err!("SHREDDING column '{name}' cannot be a partition column");
                }
                if !is_variant(field) {
                    return plan_err!("SHREDDING column '{name}' must be VARIANT");
                }
                let target = type_config.resolve(&sql_type)?;
                // TODO: Allow Variant children once Arrow's shredding kernel supports them:
                // https://github.com/apache/arrow-rs/issues/12078
                if contains_variant(&target) {
                    return plan_err!("SHREDDING layout cannot contain VARIANT; omit fields to keep them in residual data");
                }
                let udf = ScalarUDF::from(ShredVariant {
                    signature: Signature::any(1, Volatility::Immutable),
                    target: target.data_type().clone(),
                });
                expressions[index] = udf.call(vec![expressions[index].clone()]).alias(name);
            }
            // The projection fixes the storage schema before any batches reach the sink.
            // Removing the option also makes repeated analysis idempotent.
            copy.input = Arc::new(project(copy.input.as_ref().clone(), expressions)?);
            Ok(Transformed::yes(plan))
        })
        .data()
    }
}

/// Parses the `variant.shredding` option value into column layouts.
///
/// The value is a JSON object, but a spec written across several lines of SQL
/// puts literal newlines inside the JSON strings, which strict JSON rejects.
/// Escaping control characters inside strings first lets users format a long
/// layout over multiple lines instead of keeping it on one line.
fn parse_shredding_layouts(option: &str) -> Result<BTreeMap<String, String>> {
    serde_json::from_str(&escape_control_chars_in_strings(option)).map_err(|e| {
        plan_datafusion_err!(
            "SHREDDING must be a JSON object mapping column names to SQL types: {e}"
        )
    })
}

/// Returns `input` with literal control characters inside JSON strings
/// replaced by their escape sequences. Characters outside strings, and
/// existing escape sequences, are left unchanged.
fn escape_control_chars_in_strings(input: &str) -> Cow<'_, str> {
    if !input.chars().any(char::is_control) {
        return Cow::Borrowed(input);
    }
    let mut escaped = String::with_capacity(input.len());
    let mut in_string = false;
    let mut after_backslash = false;
    for c in input.chars() {
        if in_string && !after_backslash && c.is_control() {
            match c {
                '\n' => escaped.push_str(r"\n"),
                '\r' => escaped.push_str(r"\r"),
                '\t' => escaped.push_str(r"\t"),
                _ => escaped.push_str(&format!("\\u{:04x}", c as u32)),
            }
            continue;
        }
        escaped.push(c);
        if in_string {
            if after_backslash {
                after_backslash = false;
            } else if c == '\\' {
                after_backslash = true;
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '"' {
            in_string = true;
        }
    }
    Cow::Owned(escaped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shredding_layouts_allow_newlines_in_strings() {
        let layouts = parse_shredding_layouts(
            "{\"data\": \"\n  STRUCT<commit STRUCT<collection VARCHAR>>\n\"}",
        )
        .unwrap();
        assert_eq!(
            layouts["data"],
            "\n  STRUCT<commit STRUCT<collection VARCHAR>>\n"
        );
    }

    #[test]
    fn shredding_layouts_allow_tabs_and_carriage_returns() {
        let layouts = parse_shredding_layouts("{\"v\": \"STRUCT<a\tBIGINT>\r\"}").unwrap();
        assert_eq!(layouts["v"], "STRUCT<a\tBIGINT>\r");
    }

    #[test]
    fn shredding_layouts_keep_existing_escapes() {
        // An escaped quote must not end the string early, and an escaped
        // newline stays a newline in the parsed value.
        let layouts = parse_shredding_layouts(r#"{"v": "STRUCT<\"a\" BIGINT>\n"}"#).unwrap();
        assert_eq!(layouts["v"], "STRUCT<\"a\" BIGINT>\n");
    }

    #[test]
    fn shredding_layouts_reject_invalid_specs() {
        assert!(parse_shredding_layouts("not json").is_err());
        assert!(parse_shredding_layouts(r#"{"v": 1}"#).is_err());
    }
}

/// `shred_variant` function.
///
/// Note this is added by the [VariantShredding] rule only; it cannot be called directly by the user.
#[derive(Debug, Hash, PartialEq, Eq)]
struct ShredVariant {
    signature: Signature,
    target: DataType,
}

impl ShredVariant {
    fn shred(&self, mut input: VariantArray) -> Result<VariantArray> {
        if input.typed_value_column().is_some() {
            // TODO: Avoid this binary reconstruction once Arrow supports direct reshredding:
            // https://github.com/apache/arrow-rs/issues/8153
            input = unshred_variant(&input)?;
        }
        Ok(shred_variant(&input, &self.target)?)
    }
}

impl ScalarUDFImpl for ShredVariant {
    fn name(&self) -> &str {
        "__shred_variant"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("__shred_variant requires field-aware return type inference")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let [field] = take_function_args(self.name(), args.arg_fields)?;
        let input = VariantArray::try_new(new_empty_array(field.data_type()).as_ref())?;
        // The kernel validates input and target layouts and provides the output
        // schema even for empty input. Preserve extension metadata and nullability.
        let output = self.shred(input)?;
        Ok(Arc::new(
            field
                .as_ref()
                .clone()
                .with_data_type(output.data_type().clone()),
        ))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(
            |arrays| {
                let [array] = take_function_args(self.name(), arrays)?;
                let input = VariantArray::try_new(array.as_ref())?;
                Ok(self.shred(input)?.into())
            },
            vec![],
        )(&args.args)
    }
}
