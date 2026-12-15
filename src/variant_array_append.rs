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
        return_field_for_value_edit(self.name(), args, false)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        invoke_value_edit(self.name(), args, false, ValueEdit::ArrayAppend)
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
        return_field_for_value_edit(self.name(), args, true)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        invoke_value_edit(self.name(), args, true, ValueEdit::ArrayAppend)
    }
}
