// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BinaryViewArray, StructArray, cast::AsArray, new_null_array};
use arrow::compute::cast;
use arrow_schema::{DataType, Field};
use datafusion::common::{exec_datafusion_err, exec_err};
use datafusion::error::Result;
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion::scalar::ScalarValue;
use datafusion_doc::Documentation;
use datafusion_macros::user_doc;
use parquet_variant::{Variant, VariantPath};
use parquet_variant_compute::{VariantArray, VariantValueArrayBuilder, unshred_variant};

use crate::path_edit::{EditOutcome, PathEdit, edit_at_path};
use crate::shared::{
    try_field_as_variant_array, try_parse_string_columnar, try_parse_string_scalar,
};
use crate::variant_type::variant_field;

#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Deletes object fields or array elements at one or more JSONPaths, applied left to right. Missing targets and type mismatches leave the value unchanged. SQL NULL input returns SQL NULL; NULL paths are skipped. Paths must start with `$` and cannot select the root alone.",
    syntax_example = "variant_delete(v, path1[, path2, ...])",
    sql_example = r#"```sql
> SELECT variant_delete(parse_json('{"a":[1,2,3]}'), '$.a[0]', '$.a[0]') AS v;
+-----------+
| v         |
+-----------+
| {"a":[3]} |
+-----------+
```"#,
    argument(name = "v", description = "Variant expression to update."),
    argument(
        name = "path",
        description = "String expression identifying a field or array element. See [Variant paths](paths.md)."
    )
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct VariantDeleteUdf {
    signature: Signature,
}

impl Default for VariantDeleteUdf {
    fn default() -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for VariantDeleteUdf {
    fn name(&self) -> &str {
        "variant_delete"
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

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<Arc<Field>> {
        let [input, paths @ ..] = args.arg_fields else {
            return exec_err!("variant_delete requires a Variant and at least one path");
        };
        if paths.is_empty() {
            return exec_err!("variant_delete requires at least one path");
        }
        if input.data_type() != &DataType::Null {
            try_field_as_variant_array(input)?;
        }
        for path in paths {
            if !matches!(
                path.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null
            ) {
                return exec_err!("variant_delete paths must be strings");
            }
        }
        Ok(Arc::new(variant_field(self.name()).with_nullable(
            input.is_nullable() || input.data_type() == &DataType::Null,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [input, path_args @ ..] = args.args.as_slice() else {
            return exec_err!("variant_delete requires a Variant and at least one path");
        };
        if path_args.is_empty() {
            return exec_err!("variant_delete requires at least one path");
        }
        // Parse constant paths once, including on empty/NULL input, matching Spark's
        // generated execution. Dynamic paths are read only for non-NULL input rows.
        let paths = path_args
            .iter()
            .map(|arg| match arg {
                ColumnarValue::Scalar(value) if value.is_null() => Ok(DeletePath::Constant(None)),
                ColumnarValue::Scalar(value) => Ok(DeletePath::Constant(
                    try_parse_string_scalar(value)?
                        .map(|s| parse_path(s))
                        .transpose()?,
                )),
                ColumnarValue::Array(array) if array.data_type() == &DataType::Null => {
                    Ok(DeletePath::Constant(None))
                }
                ColumnarValue::Array(array) => {
                    Ok(DeletePath::Column(try_parse_string_columnar(array)?))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        let rows = arrays[0].len();
        let result: ArrayRef = if input.data_type() == DataType::Null {
            new_null_array(args.return_field.data_type(), rows)
        } else {
            let mut output = VariantValueArrayBuilder::new(rows);
            let input = VariantArray::try_new(arrays[0].as_ref())?;
            let unshredded;
            let input = if input
                .typed_value_column()
                .is_some_and(|v| v.data_type() != &DataType::Null)
            {
                // TODO: adopt Arrow's missing-metadata-key panic fix:
                // https://github.com/apache/arrow-rs/issues/11069
                unshredded = unshred_variant(&input)?;
                &unshredded
            } else {
                &input
            };
            let metadata = cast(input.metadata_column(), &DataType::BinaryView)?;
            let metadata_values = metadata.as_binary_view();
            let values = cast(input.value_column(), &DataType::BinaryView)?;
            let values = values.as_binary_view();
            for row in 0..input.len() {
                if input.is_null(row) {
                    output.append_value(Variant::Null);
                    continue;
                }
                if metadata_values.is_null(row) {
                    return exec_err!("variant_delete: missing Variant metadata");
                }
                // Full validation prevents panics in Arrow's infallible iterators.
                // Spark can skip decoding the removed subtree. TODO: use shallow
                // fallible views when available: https://github.com/apache/arrow-rs/pull/11511
                let bytes = if values.is_null(row) {
                    &[0]
                } else {
                    values.value(row)
                };
                let original = Variant::try_new(metadata_values.value(row), bytes)?;
                let mut current: Option<BinaryViewArray> = None;
                for (index, path) in paths.iter().enumerate() {
                    let dynamic;
                    let path = match path {
                        DeletePath::Constant(path) => path.as_ref(),
                        DeletePath::Column(paths) => {
                            dynamic = paths[row].map(parse_path).transpose()?;
                            dynamic.as_ref()
                        }
                    };
                    let value = match &current {
                        Some(value) => {
                            Variant::new_with_metadata(original.metadata().clone(), value.value(0))
                        }
                        None => original.clone(),
                    };
                    // Missing targets and type mismatches leave the value unchanged.
                    if index + 1 == paths.len() {
                        // Write the final result straight into Arrow's array builder.
                        let edited = match path {
                            Some(path) => matches!(
                                edit_at_path(
                                    &mut output.builder_ext(original.metadata()),
                                    value.clone(),
                                    path,
                                    &PathEdit::Delete,
                                )?,
                                EditOutcome::Edited
                            ),
                            None => false,
                        };
                        if !edited {
                            output.append_value(value);
                        }
                    } else if let Some(path) = path {
                        let mut builder = VariantValueArrayBuilder::new(1);
                        let mut row = builder.builder_ext(original.metadata());
                        if matches!(
                            edit_at_path(&mut row, value, path, &PathEdit::Delete)?,
                            EditOutcome::Edited
                        ) {
                            current = Some(builder.build()?);
                        }
                    }
                }
            }
            let DataType::Struct(storage) = args.return_field.data_type() else {
                unreachable!()
            };
            Arc::new(StructArray::try_new(
                storage.clone(),
                vec![metadata, Arc::new(output.build()?)],
                input.nulls().cloned(),
            )?)
        };
        if args
            .args
            .iter()
            .all(|arg| matches!(arg, ColumnarValue::Scalar(_)))
        {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(result))
        }
    }
}

enum DeletePath<'a> {
    Constant(Option<VariantPath<'a>>),
    Column(Vec<Option<&'a str>>),
}

fn parse_path(path: &str) -> Result<VariantPath<'_>> {
    crate::variant_path::parse_variant_path(path, false)
        .map_err(|_| exec_datafusion_err!("variant_delete: invalid path {path:?}"))
}
