// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::new_null_array;
use arrow_schema::{DataType, FieldRef};
use datafusion::common::{
    exec_datafusion_err, exec_err, internal_err, plan_err, utils::take_function_args,
};
use datafusion::error::Result;
use datafusion::functions::utils::make_scalar_function;
use datafusion::logical_expr::{ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs};
use datafusion::scalar::ScalarValue;
use parquet_variant::{
    ObjectFieldBuilder, Variant, VariantBuilderExt, VariantPath, VariantPathElement,
};
use parquet_variant_compute::VariantArrayBuilder;

use crate::shared::{
    ValidatedVariants, try_field_as_variant_array, try_parse_string_columnar,
    try_parse_string_scalar,
};
use crate::variant_conversion::{convert_to_variant, validate_source};
use crate::variant_type::{is_variant, variant_field};

// Spark VariantBuilder.appendWithDeletionImpl, appendWithArrayAppendImpl,
// appendWithInsertionImpl and appendNewPath at v4.3.0:
// https://github.com/apache/spark/blob/98bc0212c94705434471627068f41e374ccab143/common/variant/src/main/java/org/apache/spark/types/variant/VariantBuilder.java
pub(crate) enum PathEdit<'a> {
    /// Removes the target. Adds no keys, so the output reuses the input
    /// metadata, where unused names can remain, and copies untouched values as bytes.
    Delete,
    /// Appends a value to the target array. The value can bring keys the input
    /// lacks, so the output gets fresh metadata and values are re-encoded.
    ArrayAppend(&'a Variant<'a, 'a>),
    /// Adds an object field, or inserts before an array index. Missing keys are
    /// created, and arrays are padded with Variant nulls up to the index.
    Insert(&'a Variant<'a, 'a>),
}

pub(crate) enum EditOutcome {
    Edited,
    /// A key or index along the path is absent.
    Missing,
    /// A path segment, or the edit, does not fit the value it reaches.
    Mismatch,
    /// The object key to insert already exists.
    Duplicate,
}

// Spark's VariantUtil.SIZE_LIMIT.
const SIZE_LIMIT: usize = 128 * 1024 * 1024;

/// Writes `value` with `edit` applied at `path`. Unless the outcome is
/// `Edited`, nothing is written: unfinished builders roll back on drop.
pub(crate) fn edit_at_path(
    builder: &mut impl VariantBuilderExt,
    value: Variant<'_, '_>,
    path: &[VariantPathElement<'_>],
    edit: &PathEdit<'_>,
) -> Result<EditOutcome> {
    let copy_bytes = matches!(edit, PathEdit::Delete);
    match (value, path.split_first(), edit) {
        (_, None, PathEdit::Delete) => {}
        // Reached only through an existing field: inserts never target `$`, and
        // the list branch inserts before an index without descending.
        (_, None, PathEdit::Insert(_)) => return Ok(EditOutcome::Duplicate),
        (Variant::List(list), None, PathEdit::ArrayAppend(element)) => {
            let mut output = builder.try_new_list()?;
            for value in list.iter() {
                output.append_value(value);
            }
            output.append_value((*element).clone());
            output.finish();
        }
        (Variant::Object(object), Some((VariantPathElement::Field { name }, rest)), _) => {
            let mut output = builder.try_new_object()?;
            let mut outcome = EditOutcome::Missing;
            for (key, value) in object.iter() {
                if key == name.as_ref() {
                    let mut field = ObjectFieldBuilder::new(key, &mut output);
                    outcome = edit_at_path(&mut field, value, rest, edit)?;
                    if !matches!(outcome, EditOutcome::Edited) {
                        return Ok(outcome);
                    }
                } else if copy_bytes {
                    output.insert_bytes(key, value);
                } else {
                    output.insert(key, value);
                }
            }
            if let (EditOutcome::Missing, PathEdit::Insert(element)) = (&outcome, edit) {
                check_padding(0, rest)?;
                let mut field = ObjectFieldBuilder::new(name, &mut output);
                insert_new_path(&mut field, rest, element)?;
                outcome = EditOutcome::Edited;
            }
            if matches!(outcome, EditOutcome::Edited) {
                output.finish();
            }
            return Ok(outcome);
        }
        (Variant::List(list), Some((VariantPathElement::Index { index }, rest)), _) => {
            let mut output = builder.try_new_list()?;
            let mut outcome = EditOutcome::Missing;
            for (i, value) in list.iter().enumerate() {
                if i == *index {
                    if let (PathEdit::Insert(element), []) = (edit, rest) {
                        output.append_value((*element).clone());
                        output.append_value(value);
                        outcome = EditOutcome::Edited;
                        continue;
                    }
                    outcome = edit_at_path(&mut output, value, rest, edit)?;
                    if !matches!(outcome, EditOutcome::Edited) {
                        return Ok(outcome);
                    }
                } else if copy_bytes {
                    output.append_value_bytes(value);
                } else {
                    output.append_value(value);
                }
            }
            if let (EditOutcome::Missing, PathEdit::Insert(element)) = (&outcome, edit) {
                check_padding(index - list.len(), rest)?;
                for _ in list.len()..*index {
                    output.append_null();
                }
                insert_new_path(&mut output, rest, element)?;
                outcome = EditOutcome::Edited;
            }
            if matches!(outcome, EditOutcome::Edited) {
                output.finish();
            }
            return Ok(outcome);
        }
        _ => return Ok(EditOutcome::Mismatch),
    }
    Ok(EditOutcome::Edited)
}

/// Writes `value` under fresh containers for `path`, as Spark's `appendNewPath`.
fn insert_new_path(
    builder: &mut impl VariantBuilderExt,
    path: &[VariantPathElement<'_>],
    value: &Variant<'_, '_>,
) -> Result<()> {
    match path.split_first() {
        None => builder.append_value(value.clone()),
        Some((VariantPathElement::Field { name }, rest)) => {
            let mut object = builder.try_new_object()?;
            insert_new_path(&mut ObjectFieldBuilder::new(name, &mut object), rest, value)?;
            object.finish();
        }
        Some((VariantPathElement::Index { index }, rest)) => {
            let mut list = builder.try_new_list()?;
            for _ in 0..*index {
                list.append_null();
            }
            insert_new_path(&mut list, rest, value)?;
            list.finish();
        }
        Some((VariantPathElement::ListElement, _)) => {
            return internal_err!("Spark Variant paths have no `[*]` segment");
        }
    }
    Ok(())
}

/// Errors before writing when the Variant nulls an insert pads, `nulls` here and
/// those for the index segments of `rest`, alone exceed Spark's size limit. Each
/// costs a value byte and an offset at least as wide as Spark's `getIntegerSize`
/// of the null count, so Spark fails with VARIANT_SIZE_LIMIT too.
fn check_padding(nulls: usize, rest: &[VariantPathElement<'_>]) -> Result<()> {
    let bytes = |nulls: usize| {
        let offset = match nulls {
            0..=0xFF => 1,
            0x100..=0xFFFF => 2,
            0x1_0000..=0xFF_FFFF => 3,
            _ => 4,
        };
        nulls * (1 + offset)
    };
    let indices = rest.iter().filter_map(|segment| match segment {
        VariantPathElement::Index { index } => Some(*index),
        _ => None,
    });
    let size = indices.fold(bytes(nulls), |size, index| {
        size.saturating_add(bytes(index))
    });
    if size > SIZE_LIMIT {
        return exec_err!(
            "padding the inserted path with nulls exceeds the 128 MiB Variant size limit"
        );
    }
    Ok(())
}

/// A path edit that writes a value at its path.
#[derive(Clone, Copy)]
pub(crate) enum ValueEdit {
    ArrayAppend,
    Insert,
}

impl ValueEdit {
    fn path_edit<'a>(self, value: &'a Variant<'a, 'a>) -> PathEdit<'a> {
        match self {
            Self::ArrayAppend => PathEdit::ArrayAppend(value),
            Self::Insert => PathEdit::Insert(value),
        }
    }
}

/// Planning checks for `(v, path, value)` functions. Structs and maps are
/// rejected as Spark's `checkInputDataTypes` does.
pub(crate) fn return_field_for_value_edit(
    name: &str,
    args: ReturnFieldArgs,
    safe: bool,
) -> Result<FieldRef> {
    let [input, path, value] = take_function_args(name, args.arg_fields)?;
    if input.data_type() != &DataType::Null {
        try_field_as_variant_array(input)?;
    }
    if !(path.data_type().is_string() || path.data_type() == &DataType::Null) {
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

/// With `safe`, a path mismatch or duplicate key yields NULL. Spark's try mode
/// still raises invalid-path, size-limit and malformed-input errors.
pub(crate) fn invoke_value_edit(
    name: &str,
    args: ScalarFunctionArgs,
    safe: bool,
    kind: ValueEdit,
) -> Result<ColumnarValue> {
    let [_, path, _] = take_function_args(name, &args.args)?;
    let allow_root = matches!(kind, ValueEdit::ArrayAppend);
    // Like Spark's generated code, parse a constant path even when no row reads it.
    let constant_path = match path {
        ColumnarValue::Scalar(ScalarValue::Null) | ColumnarValue::Array(_) => None,
        ColumnarValue::Scalar(path) => try_parse_string_scalar(path)?
            .map(|path| parse_path(name, path, allow_root))
            .transpose()?,
    };
    let value = if is_variant(&args.arg_fields[2]) || args.args[2].data_type() == DataType::Null {
        args.args[2].clone()
    } else {
        convert_to_variant(&args.args[2], false)?
    };
    let return_type = args.return_field.data_type();
    make_scalar_function(
        |arrays| {
            let [inputs, paths, values] = take_function_args(name, arrays)?;
            if arrays.iter().any(|a| a.data_type() == &DataType::Null) {
                return Ok(new_null_array(return_type, inputs.len()));
            }
            let inputs = ValidatedVariants::try_new(inputs.as_ref())?;
            let paths = try_parse_string_columnar(paths)?;
            let values = ValidatedVariants::try_new(values.as_ref())?;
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
                        dynamic = parse_path(name, path_text, allow_root)?;
                        &dynamic
                    }
                };
                let input = inputs.value(row)?;
                let value = values.value(row)?;
                let edit = kind.path_edit(&value);
                match edit_at_path(&mut output, input.clone(), path, &edit)? {
                    EditOutcome::Edited => {}
                    EditOutcome::Missing => output.append_variant(input),
                    EditOutcome::Mismatch | EditOutcome::Duplicate if safe => output.append_null(),
                    EditOutcome::Mismatch => {
                        return exec_err!(
                            "{name}: path {path_text:?} is incompatible with the Variant value"
                        );
                    }
                    EditOutcome::Duplicate => {
                        return exec_err!(
                            "{name}: path {path_text:?} names an existing object key"
                        );
                    }
                }
            }
            Ok(Arc::new(output.build().into_inner()))
        },
        vec![],
    )(&[args.args[0].clone(), args.args[1].clone(), value])
}

fn parse_path<'a>(name: &str, path: &'a str, allow_root: bool) -> Result<VariantPath<'a>> {
    crate::variant_path::parse_variant_path(path, allow_root)
        .map_err(|_| exec_datafusion_err!("{name}: invalid path {path:?}"))
}
