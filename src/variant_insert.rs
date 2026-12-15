// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow_schema::{DataType, FieldRef};
use datafusion::error::Result;
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_doc::Documentation;
use datafusion_macros::user_doc;

use crate::path_edit::{ValueEdit, invoke_value_edit, return_field_for_value_edit};
use crate::variant_type::variant_field;

/// Insert a value into a Variant at a path, as Spark 4.3 `variant_insert`.
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Inserts a value at a JSONPath. An object key adds a field, and errors if the field already exists. An array index inserts before that element, or pads with Variant nulls past the end. Missing intermediate keys and indices are created. Errors when a path segment does not match the value it reaches. `$` alone is rejected. Returns NULL if any argument is SQL NULL.",
    syntax_example = "variant_insert(v, path, value)",
    sql_example = r#"```sql
> SELECT variant_insert(parse_json('{"a":[1,3]}'), '$.a[1]', 2) AS v;
+---------------+
| v             |
+---------------+
| {"a":[1,2,3]} |
+---------------+
```"#,
    argument(name = "v", description = "Variant expression to update."),
    argument(
        name = "path",
        description = "String expression identifying where to insert. See [Variant paths](paths.md)."
    ),
    argument(
        name = "value",
        description = "Variant, or any value `CAST(... AS VARIANT)` accepts, to insert."
    ),
    related_udf(name = "try_variant_insert")
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct VariantInsertUdf {
    signature: Signature,
}

impl Default for VariantInsertUdf {
    fn default() -> Self {
        Self {
            signature: Signature::any(3, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for VariantInsertUdf {
    fn name(&self) -> &str {
        "variant_insert"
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
        return_field_for_value_edit(self.name(), args, false)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        invoke_value_edit(self.name(), args, false, ValueEdit::Insert)
    }
}

/// Like `variant_insert`, but returns NULL instead of a duplicate-key or path
/// mismatch error, as Spark 4.3 `try_variant_insert`.
#[user_doc(
    doc_section(label = "Variant Functions"),
    description = "Like `variant_insert`, but returns NULL when the field already exists or a path segment does not match the value it reaches. Invalid paths, padding past the 128 MiB size limit and malformed Variant values still raise an error.",
    syntax_example = "try_variant_insert(v, path, value)",
    sql_example = r#"```sql
> SELECT try_variant_insert(parse_json('{"a":1}'), '$.a', 2) IS NULL AS duplicate;
+-----------+
| duplicate |
+-----------+
| true      |
+-----------+
```"#,
    argument(name = "v", description = "Variant expression to update."),
    argument(
        name = "path",
        description = "String expression identifying where to insert. See [Variant paths](paths.md)."
    ),
    argument(
        name = "value",
        description = "Variant, or any value `CAST(... AS VARIANT)` accepts, to insert."
    ),
    related_udf(name = "variant_insert")
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct TryVariantInsertUdf {
    signature: Signature,
}

impl Default for TryVariantInsertUdf {
    fn default() -> Self {
        Self {
            signature: Signature::any(3, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for TryVariantInsertUdf {
    fn name(&self) -> &str {
        "try_variant_insert"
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
        return_field_for_value_edit(self.name(), args, true)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        invoke_value_edit(self.name(), args, true, ValueEdit::Insert)
    }
}
