// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::new_null_array;
use arrow::compute::CastOptions;
use arrow_schema::{DataType, FieldRef};
use datafusion::common::{exec_datafusion_err, exec_err, plan_err, utils::take_function_args};
use datafusion::error::Result;
use datafusion::functions::utils::make_scalar_function;
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion::scalar::ScalarValue;
use datafusion_doc::Documentation;
use datafusion_macros::user_doc;
use parquet_variant::VariantPath;
use parquet_variant_compute::{VariantArrayBuilder, cast_to_variant_with_options};

use crate::path_edit::{EditOutcome, PathEdit, edit_at_path};
use crate::shared::{
    ValidatedVariants, try_field_as_variant_array, try_parse_string_columnar,
    try_parse_string_scalar,
};
use crate::variant_conversion::validate_source;
use crate::variant_type::{is_variant, variant_field};

/// Append a value to an array inside a Variant, as Spark 4.3 `variant_array_append`.
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Appends a value to the array at a JSONPath. `$` targets the root. A missing object key or out-of-range array index leaves the value unchanged. Errors when the target is not an array or a path segment does not match the value it reaches. Returns NULL if any argument is SQL NULL. A Variant null value is appended as an element.",
    syntax_example = "variant_array_append(v, path, value)",
    sql_example = r#"```sql
> SELECT variant_array_append(parse_json('{"a":[1,2]}'), '$.a', 3) AS v;
+---------------+
| v             |
+---------------+
| {"a":[1,2,3]} |
+---------------+
```"#,
    argument(name = "v", description = "Variant expression to update."),
    argument(
        name = "path",
        description = "String expression identifying the target array. See [Variant paths](paths.md)."
    ),
    argument(
        name = "value",
        description = "Variant, or any value `CAST(... AS VARIANT)` accepts, to append."
    ),
    related_udf(name = "try_variant_array_append")
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct VariantArrayAppendUdf {
    signature: Signature,
}

impl Default for VariantArrayAppendUdf {
    fn default() -> Self {
        Self {
            signature: Signature::any(3, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for VariantArrayAppendUdf {
    fn name(&self) -> &str {
        "variant_array_append"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn return_type(&self, _types: &[DataType]) -> Result<DataType> {
        Ok(variant_field(self.name()).data_type().clone())
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        return_field_for_append(self.name(), args, false)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        invoke_append(self.name(), args, false)
    }
}

/// Like `variant_array_append`, but returns NULL instead of a path mismatch error,
/// as Spark 4.3 `try_variant_array_append`.
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Like `variant_array_append`, but returns NULL when the target is not an array or a path segment does not match the value it reaches. Invalid paths and malformed Variant values still raise an error.",
    syntax_example = "try_variant_array_append(v, path, value)",
    sql_example = r#"```sql
> SELECT try_variant_array_append(parse_json('{"a":1}'), '$.a', 2) IS NULL AS mismatch;
+----------+
| mismatch |
+----------+
| true     |
+----------+
```"#,
    argument(name = "v", description = "Variant expression to update."),
    argument(
        name = "path",
        description = "String expression identifying the target array. See [Variant paths](paths.md)."
    ),
    argument(
        name = "value",
        description = "Variant, or any value `CAST(... AS VARIANT)` accepts, to append."
    ),
    related_udf(name = "variant_array_append")
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct TryVariantArrayAppendUdf {
    signature: Signature,
}

impl Default for TryVariantArrayAppendUdf {
    fn default() -> Self {
        Self {
            signature: Signature::any(3, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for TryVariantArrayAppendUdf {
    fn name(&self) -> &str {
        "try_variant_array_append"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn return_type(&self, _types: &[DataType]) -> Result<DataType> {
        Ok(variant_field(self.name()).data_type().clone())
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        return_field_for_append(self.name(), args, true)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        invoke_append(self.name(), args, true)
    }
}

fn return_field_for_append(name: &str, args: ReturnFieldArgs, safe: bool) -> Result<FieldRef> {
    let [input, path, value] = take_function_args(name, args.arg_fields)?;
    if input.data_type() != &DataType::Null {
        try_field_as_variant_array(input)?;
    }
    if !matches!(
        path.data_type(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null
    ) {
        return plan_err!("{name} path must be a string");
    }
    if !is_variant(value) {
        validate_source(value, false)?;
    }
    let nullable = safe
        || args
            .arg_fields
            .iter()
            .any(|field| field.is_nullable() || field.data_type() == &DataType::Null);
    Ok(Arc::new(variant_field(name).with_nullable(nullable)))
}

/// With `safe`, a path mismatch yields NULL. Spark's try mode still raises
/// invalid-path and malformed-input errors.
fn invoke_append(name: &str, args: ScalarFunctionArgs, safe: bool) -> Result<ColumnarValue> {
    let [_, path, _] = take_function_args(name, &args.args)?;
    // Like Spark's generated code, parse a constant path even when no row reads it.
    let constant_path = match path {
        ColumnarValue::Scalar(ScalarValue::Null) | ColumnarValue::Array(_) => None,
        ColumnarValue::Scalar(path) => try_parse_string_scalar(path)?
            .map(|path| parse_path(name, path))
            .transpose()?,
    };
    let value_is_variant = is_variant(&args.arg_fields[2]);
    let return_type = args.return_field.data_type();
    make_scalar_function(
        |arrays| {
            let [inputs, paths, values] = take_function_args(name, arrays)?;
            if arrays.iter().any(|a| a.data_type() == &DataType::Null) {
                return Ok(new_null_array(return_type, inputs.len()));
            }
            let inputs = ValidatedVariants::try_new(inputs.as_ref())?;
            let paths = try_parse_string_columnar(paths)?;
            let values = if value_is_variant {
                ValidatedVariants::try_new(values.as_ref())?
            } else {
                let options = CastOptions {
                    safe: false,
                    ..Default::default()
                };
                let values = cast_to_variant_with_options(values.as_ref(), &options)?;
                ValidatedVariants::try_new(values.inner())?
            };
            let mut output = VariantArrayBuilder::new(paths.len());
            for (row, path_text) in paths.into_iter().enumerate() {
                let Some(path_text) = path_text else {
                    output.append_null();
                    continue;
                };
                if inputs.is_null(row) || values.is_null(row) {
                    output.append_null();
                    continue;
                }
                let dynamic;
                let path = match &constant_path {
                    Some(path) => path,
                    None => {
                        dynamic = parse_path(name, path_text)?;
                        &dynamic
                    }
                };
                let input = inputs.value(row)?;
                let value = values.value(row)?;
                let edit = PathEdit::ArrayAppend(&value);
                match edit_at_path(&mut output, input.clone(), path, &edit)? {
                    EditOutcome::Edited => {}
                    EditOutcome::Missing => output.append_variant(input),
                    EditOutcome::Mismatch if safe => output.append_null(),
                    EditOutcome::Mismatch => {
                        return exec_err!(
                            "{name}: path {path_text:?} is incompatible with the Variant value"
                        );
                    }
                }
            }
            Ok(Arc::new(output.build().into_inner()))
        },
        vec![],
    )(&args.args)
}

fn parse_path<'a>(name: &str, path: &'a str) -> Result<VariantPath<'a>> {
    crate::variant_path::parse_variant_path(path, true)
        .map_err(|_| exec_datafusion_err!("{name}: invalid path {path:?}"))
}
