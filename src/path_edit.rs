// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use datafusion::error::Result;
use parquet_variant::{ObjectFieldBuilder, Variant, VariantBuilderExt, VariantPathElement};

// Spark VariantBuilder.appendWithDeletionImpl and appendWithArrayAppendImpl at v4.3.0:
// https://github.com/apache/spark/blob/98bc0212c94705434471627068f41e374ccab143/common/variant/src/main/java/org/apache/spark/types/variant/VariantBuilder.java
pub(crate) enum PathEdit<'a> {
    /// Removes the target. Adds no keys, so the output reuses the input
    /// metadata, where unused names can remain, and copies untouched values as bytes.
    Delete,
    /// Appends a value to the target array. The value can bring keys the input
    /// lacks, so the output gets fresh metadata and values are re-encoded.
    ArrayAppend(&'a Variant<'a, 'a>),
}

pub(crate) enum EditOutcome {
    Edited,
    /// A key or index along the path is absent.
    Missing,
    /// A path segment, or the edit, does not fit the value it reaches.
    Mismatch,
}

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
            if matches!(outcome, EditOutcome::Edited) {
                output.finish();
            }
            return Ok(outcome);
        }
        _ => return Ok(EditOutcome::Mismatch),
    }
    Ok(EditOutcome::Edited)
}
