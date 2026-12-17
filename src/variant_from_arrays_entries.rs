// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark `variant_from_arrays` and `variant_from_entries`, from
//! `VariantExpressionEvalUtils.variantFromArrays` and `variantFromEntries` at
//! <https://github.com/apache/spark/blob/d402fbca304a66815a443f9e95484dbe5878a1c2/sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/expressions/variant/VariantExpressionEvalUtils.scala>

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, ListArray, make_array, new_null_array};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::cast;
use arrow_schema::{DataType, Field, FieldRef};
use datafusion::common::{exec_datafusion_err, exec_err, plan_err, utils::take_function_args};
use datafusion::error::Result;
use datafusion::functions::utils::make_scalar_function;
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_doc::Documentation;
use datafusion_macros::user_doc;
use parquet_variant::{Variant, VariantBuilderExt};
use parquet_variant_compute::VariantArrayBuilder;

use crate::shared::{ValidatedVariants, try_parse_string_columnar};
use crate::variant_conversion::{convert_to_variant, validate_source};
use crate::variant_type::{is_variant, variant_field};

/// Build a Variant object from arrays of keys and values, as Spark 4.4
/// `variant_from_arrays`.
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Creates a Variant object from an array of keys and an array of values. Keys must be non-null strings and must not repeat, and the two arrays must have the same length. NULL values become Variant null. Returns NULL if either array is NULL.",
    syntax_example = "variant_from_arrays(keys, values)",
    sql_example = r#"```sql
> SELECT variant_from_arrays(['a', 'b'], [1, 2]) AS v;
+---------------+
| v             |
+---------------+
| {"a":1,"b":2} |
+---------------+
```"#,
    argument(
        name = "keys",
        description = "Array of strings used as the object keys."
    ),
    argument(
        name = "values",
        description = "Array of values, with the same length as `keys`. Elements can be anything `to_variant_object` or `CAST(... AS VARIANT)` accepts, or Variant."
    ),
    related_udf(name = "variant_from_entries"),
    related_udf(name = "to_variant_object")
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct VariantFromArraysUdf {
    signature: Signature,
}

impl Default for VariantFromArraysUdf {
    fn default() -> Self {
        Self {
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for VariantFromArraysUdf {
    fn name(&self) -> &str {
        "variant_from_arrays"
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
        let name = self.name();
        let [keys, values] = take_function_args(name, args.arg_fields)?;
        if let Some(key) = list_element(name, keys)?
            && !(key.data_type().is_string() || key.data_type() == &DataType::Null)
        {
            return plan_err!("{name} keys must be an array of strings");
        }
        if let Some(value) = list_element(name, values)? {
            validate_value(value)?;
        }
        Ok(Arc::new(
            variant_field(name).with_nullable(keys.is_nullable() || values.is_nullable()),
        ))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let name = self.name();
        let value_field = list_element(name, &args.arg_fields[1])?.cloned();
        let return_type = args.return_field.data_type();
        make_scalar_function(
            |arrays| {
                let [keys, values] = take_function_args(name, arrays)?;
                let (Some(keys), Some(values), Some(value_field)) =
                    (as_list(keys)?, as_list(values)?, &value_field)
                else {
                    return Ok(new_null_array(return_type, keys.len()));
                };
                let live = |row| keys.is_valid(row) && values.is_valid(row);
                let key_range = element_range(&keys);
                let value_range = element_range(&values);
                let key_strings = strings(keys.values(), key_range.clone())?;
                let value_variants = variants(
                    values.values(),
                    value_field,
                    value_range.clone(),
                    &values,
                    live,
                )?;
                let mut output = VariantArrayBuilder::new(keys.len());
                for row in 0..keys.len() {
                    if !live(row) {
                        output.append_null();
                        continue;
                    }
                    let row_keys = row_range(&keys, row, key_range.start);
                    let row_values = row_range(&values, row, value_range.start);
                    if row_keys.len() != row_values.len() {
                        return exec_err!(
                            "{name}: the keys and values arrays must have the same length"
                        );
                    }
                    append_object(
                        &mut output,
                        name,
                        &key_strings[row_keys],
                        &value_variants,
                        row_values.start,
                    )?;
                }
                Ok(Arc::new(output.build().into_inner()))
            },
            vec![],
        )(&args.args)
    }
}

/// Build a Variant object from an array of key/value structs, as Spark 4.4
/// `variant_from_entries`.
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Creates a Variant object from an array of key/value structs. Each struct has two fields: a string key and a value. Keys must be non-null and must not repeat. NULL values become Variant null. Returns NULL if the array or any of its entries is NULL.",
    syntax_example = "variant_from_entries(entries)",
    sql_example = r#"```sql
> SELECT variant_from_entries([named_struct('k', 'a', 'v', 1), named_struct('k', 'b', 'v', 2)]) AS v;
+---------------+
| v             |
+---------------+
| {"a":1,"b":2} |
+---------------+
```"#,
    argument(
        name = "entries",
        description = "Array of two-field structs. The first field is the key, and the second is a value that `to_variant_object` or `CAST(... AS VARIANT)` accepts, or Variant."
    ),
    related_udf(name = "variant_from_arrays"),
    related_udf(name = "to_variant_object")
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct VariantFromEntriesUdf {
    signature: Signature,
}

impl Default for VariantFromEntriesUdf {
    fn default() -> Self {
        Self {
            signature: Signature::any(1, Volatility::Immutable),
        }
    }
}

impl VariantFromEntriesUdf {
    /// The value field of the entry structs, or `None` for an untyped NULL.
    fn value_field<'a>(&self, entries: &'a Field) -> Result<Option<&'a FieldRef>> {
        let name = self.name();
        let Some(entry) = list_element(name, entries)? else {
            return Ok(None);
        };
        match entry.data_type() {
            DataType::Struct(fields) if fields.len() == 2 && fields[0].data_type().is_string() => {
                Ok(Some(&fields[1]))
            }
            _ => plan_err!("{name} requires an array of (string key, value) structs"),
        }
    }
}

impl ScalarUDFImpl for VariantFromEntriesUdf {
    fn name(&self) -> &str {
        "variant_from_entries"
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
        let [entries] = take_function_args(self.name(), args.arg_fields)?;
        if let Some(value) = self.value_field(entries)? {
            validate_value(value)?;
        }
        // A NULL entry also makes the result NULL.
        let nullable = entries.is_nullable()
            || list_element(self.name(), entries)?.is_none_or(|entry| entry.is_nullable());
        Ok(Arc::new(variant_field(self.name()).with_nullable(nullable)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let name = self.name();
        let value_field = self.value_field(&args.arg_fields[0])?.cloned();
        let return_type = args.return_field.data_type();
        make_scalar_function(
            |arrays| {
                let [entries] = take_function_args(name, arrays)?;
                let (Some(entries), Some(value_field)) = (as_list(entries)?, &value_field) else {
                    return Ok(new_null_array(return_type, entries.len()));
                };
                let structs = entries.values().as_struct();
                // A NULL entry makes the whole result NULL, as in Spark, where
                // this is checked before any value is converted.
                let live = |row| {
                    entries.is_valid(row)
                        && row_range(&entries, row, 0).all(|entry| structs.is_valid(entry))
                };
                let range = element_range(&entries);
                let key_strings = strings(structs.column(0), range.clone())?;
                let value_variants = variants(
                    structs.column(1),
                    value_field,
                    range.clone(),
                    &entries,
                    live,
                )?;
                let mut output = VariantArrayBuilder::new(entries.len());
                for row in 0..entries.len() {
                    if !live(row) {
                        output.append_null();
                        continue;
                    }
                    let row_entries = row_range(&entries, row, range.start);
                    let start = row_entries.start;
                    append_object(
                        &mut output,
                        name,
                        &key_strings[row_entries],
                        &value_variants,
                        start,
                    )?;
                }
                Ok(Arc::new(output.build().into_inner()))
            },
            vec![],
        )(&args.args)
    }
}

/// The element field of an array argument, or `None` for an untyped NULL.
fn list_element<'a>(name: &str, field: &'a Field) -> Result<Option<&'a FieldRef>> {
    match field.data_type() {
        DataType::Null => Ok(None),
        DataType::List(element)
        | DataType::LargeList(element)
        | DataType::FixedSizeList(element, _) => Ok(Some(element)),
        _ => plan_err!("{name} requires array arguments"),
    }
}

/// Spark accepts Variant values and anything `to_variant_object` converts.
fn validate_value(field: &Field) -> Result<()> {
    if is_variant(field) {
        Ok(())
    } else {
        validate_source(field, true)
    }
}

/// `array` as a `ListArray`, or `None` for an untyped NULL.
fn as_list(array: &ArrayRef) -> Result<Option<ListArray>> {
    Ok(match array.data_type() {
        DataType::Null => None,
        DataType::List(_) => Some(array.as_list().clone()),
        DataType::LargeList(element) | DataType::FixedSizeList(element, _) => Some(
            cast(array, &DataType::List(Arc::clone(element)))?
                .as_list()
                .clone(),
        ),
        data_type => return exec_err!("expected an array, got {data_type}"),
    })
}

/// The elements of `list` that its rows reference.
fn element_range(list: &ListArray) -> Range<usize> {
    let offsets = list.value_offsets();
    offsets[0] as usize..offsets[offsets.len() - 1] as usize
}

/// The elements of `row`, relative to `base`.
fn row_range(list: &ListArray, row: usize, base: usize) -> Range<usize> {
    let offsets = list.value_offsets();
    offsets[row] as usize - base..offsets[row + 1] as usize - base
}

fn strings(array: &ArrayRef, range: Range<usize>) -> Result<Vec<Option<&str>>> {
    if array.data_type() == &DataType::Null {
        return Ok(vec![None; range.len()]);
    }
    let mut strings = try_parse_string_columnar(array)?;
    strings.truncate(range.end);
    strings.drain(..range.start);
    Ok(strings)
}

/// Converts the elements in `range` to Variant. Like Spark, values in rows
/// that are not `live` are never converted, so they raise no errors.
fn variants(
    array: &ArrayRef,
    field: &Field,
    range: Range<usize>,
    list: &ListArray,
    live: impl Fn(usize) -> bool,
) -> Result<ValidatedVariants> {
    let array = array.slice(range.start, range.len());
    if is_variant(field) {
        return ValidatedVariants::try_new(array.as_ref());
    }
    let dead = (0..list.len()).filter(|&row| !live(row));
    let mut mask = None;
    for row in dead {
        let elements = row_range(list, row, range.start);
        if !elements.is_empty() {
            mask.get_or_insert_with(|| vec![true; range.len()])[elements].fill(false);
        }
    }
    let array = match mask {
        Some(mask) if array.data_type() != &DataType::Null => {
            let mask = NullBuffer::new(BooleanBuffer::from(mask));
            let nulls = NullBuffer::union(array.nulls(), Some(&mask));
            make_array(array.to_data().into_builder().nulls(nulls).build()?)
        }
        _ => array,
    };
    let ColumnarValue::Array(variants) = convert_to_variant(&ColumnarValue::Array(array), false)?
    else {
        unreachable!("an array converts to an array");
    };
    ValidatedVariants::try_new(variants.as_ref())
}

/// Appends an object built from `keys` and the values starting at `start`.
/// NULL values become Variant null. Like Spark, a NULL key is reported before
/// a duplicate key.
fn append_object(
    output: &mut VariantArrayBuilder,
    name: &str,
    keys: &[Option<&str>],
    values: &ValidatedVariants,
    start: usize,
) -> Result<()> {
    if keys.iter().any(Option::is_none) {
        return exec_err!("{name}: object keys must not be NULL");
    }
    let mut object = output.try_new_object()?.with_validate_unique_fields(true);
    for (i, key) in keys.iter().flatten().enumerate() {
        let value = if values.is_null(start + i) {
            Variant::Null
        } else {
            values.value(start + i)?
        };
        // The value is already validated, so with unique fields enforced a
        // failed insert is a duplicate key.
        object
            .try_insert(key, value)
            .map_err(|_| exec_datafusion_err!("{name}: duplicate object key {key:?}"))?;
    }
    object.finish();
    Ok(())
}
