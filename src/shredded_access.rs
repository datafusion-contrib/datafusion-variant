// SPDX-License-Identifier: Apache-2.0

//! Rewrites Variant getters so the Parquet reader reads only the shredded
//! leaves that a path needs.
//!
//! For a file column `v` stored as
//!
//! ```text
//! v: Struct<metadata, value, typed_value: Struct<x: Struct<value, typed_value: Int64>>>
//! ```
//!
//! the getter `variant_get(v, '$.x')` becomes
//!
//! ```text
//! variant_get(
//!   variant_from_parts(
//!     get_field(v, 'metadata'),
//!     get_field(v, 'typed_value', 'x', 'value'),
//!     get_field(v, 'typed_value', 'x', 'typed_value')),
//!   '$')
//! ```
//!
//! and, when the getter requests the shredded type itself,
//! `try_variant_get(v, '$.x', 'BIGINT')` becomes
//!
//! ```text
//! CASE WHEN get_field(v, 'typed_value', 'x', 'typed_value') IS NOT NULL
//!      THEN get_field(v, 'typed_value', 'x', 'typed_value')
//!      ELSE try_variant_get(variant_from_parts(metadata, x.value, NULL), '$', 'BIGINT')
//! END
//! ```
//!
//! DataFusion's Parquet reader already maps `get_field` chains to Parquet
//! leaves, so the top-level `value` column and the other shredded fields are
//! never read. Skipping the top-level `value` is correct: the Variant spec
//! forbids a shredded field name from also appearing in the residual `value`,
//! and a row whose `typed_value` is not an object has no field `x`.

use std::fmt::{self, Display, Formatter};
use std::hash::Hash;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, RecordBatch, StructArray};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Schema};
use datafusion::common::{Result, ScalarValue};
use datafusion::config::ConfigOptions;
use datafusion::functions::core::getfield::GetFieldFunc;
use datafusion::logical_expr::ScalarUDF;
use datafusion::physical_expr::expressions::{CaseExpr, Column, Literal, is_not_null};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_plan::ColumnarValue;
use parquet_variant::VariantPathElement;
use parquet_variant_compute::VariantType;

use crate::variant_path::parse_variant_path;
use crate::{TryVariantGetUdf, VariantGetUdf};

/// Returns a rewrite of `expr` that reads only shredded leaves of `file_schema`,
/// or `None` if `expr` is not a getter on a shredded path.
///
/// `expr` refers to the table schema. The returned expression refers to
/// `file_schema` by index.
pub(crate) fn rewrite_shredded_getter(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &Schema,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let Some(func) = expr.downcast_ref::<ScalarFunctionExpr>() else {
        return Ok(None);
    };
    let inner = func.fun().inner();
    let is_getter = inner.downcast_ref::<VariantGetUdf>().is_some()
        || inner.downcast_ref::<TryVariantGetUdf>().is_some();
    let is_try = inner.downcast_ref::<TryVariantGetUdf>().is_some();
    if !is_getter {
        return Ok(None);
    }
    let args = func.args();
    let (Some(column), Some(path)) = (
        args.first().and_then(|a| a.downcast_ref::<Column>()),
        args.get(1)
            .and_then(|a| a.downcast_ref::<Literal>())
            .and_then(|l| l.value().try_as_str().flatten()),
    ) else {
        return Ok(None);
    };
    let Ok(index) = file_schema.index_of(column.name()) else {
        return Ok(None);
    };
    let file_field = file_schema.field(index);

    // Only object paths (`$.a.b`) can be resolved to shredded leaves.
    let mut names = Vec::new();
    for element in parse_variant_path(path, true)?.iter() {
        match element {
            VariantPathElement::Field { name } => names.push(name.to_string()),
            _ => return Ok(None),
        }
    }
    if names.is_empty() {
        return Ok(None);
    }

    // Walk `typed_value.<name>` for every path component.
    let mut field_path = Vec::new();
    let mut current = file_field.data_type();
    for name in &names {
        let Some(typed_value) = child(current, "typed_value") else {
            return Ok(None);
        };
        let Some(shredded) = child(typed_value, name) else {
            return Ok(None);
        };
        field_path.push("typed_value".to_string());
        field_path.push(name.clone());
        current = shredded;
    }
    // `current` is the shredded field: `Struct<value?, typed_value?>`.
    let file_column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(column.name(), index));
    let config = Arc::new(func.config_options().clone());
    // `ScalarFunctionExpr` stores its return field, so the schema is unused.
    let return_field = func.return_field(file_schema)?;
    let leaf = |extra: &[&str]| -> Result<Arc<dyn PhysicalExpr>> {
        let path = field_path
            .iter()
            .map(String::as_str)
            .chain(extra.iter().copied())
            .collect::<Vec<_>>();
        get_field(&file_column, &path, file_schema, &config)
    };
    let metadata = get_field(&file_column, &["metadata"], file_schema, &config)?;
    let value = child(current, "value")
        .map(|_| leaf(&["value"]))
        .transpose()?;
    let typed_value = child(current, "typed_value")
        .map(|_| leaf(&["typed_value"]))
        .transpose()?;

    if value.is_none() && typed_value.is_none() {
        return Ok(None);
    }

    let assembled = |typed_value: Option<Arc<dyn PhysicalExpr>>| -> Arc<dyn PhysicalExpr> {
        Arc::new(VariantFromPartsExpr::new(
            Arc::clone(&metadata),
            value.clone(),
            typed_value,
        ))
    };
    let getter = |input: Arc<dyn PhysicalExpr>| -> Arc<dyn PhysicalExpr> {
        let mut new_args = args.to_vec();
        new_args[0] = input;
        new_args[1] = Arc::new(Literal::new(ScalarValue::Utf8(Some("$".into()))));
        Arc::new(ScalarFunctionExpr::new(
            func.name(),
            Arc::new(func.fun().clone()),
            new_args,
            Arc::clone(&return_field),
            Arc::clone(&config),
        ))
    };

    // When the getter returns exactly the shredded type, prefer the typed
    // column directly and only decode Variant bytes for the residual rows.
    // The `CASE` form also exposes the typed leaf to statistics pruning.
    if is_try
        && let Some(typed) = &typed_value
        && typed.data_type(file_schema)? == *return_field.data_type()
    {
        // Without a `value` column every present row is in the typed column.
        if value.is_none() {
            return Ok(Some(Arc::clone(typed)));
        }
        let when = is_not_null(Arc::clone(typed))?;
        let fallback = getter(assembled(None));
        return Ok(Some(Arc::new(CaseExpr::try_new(
            None,
            vec![(when, Arc::clone(typed))],
            Some(fallback),
        )?)));
    }

    Ok(Some(getter(assembled(typed_value))))
}

fn child<'a>(data_type: &'a DataType, name: &str) -> Option<&'a DataType> {
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .find(|f| f.name() == name)
            .map(|f| f.data_type()),
        _ => None,
    }
}

fn get_field(
    base: &Arc<dyn PhysicalExpr>,
    path: &[&str],
    schema: &Schema,
    config: &Arc<ConfigOptions>,
) -> Result<Arc<dyn PhysicalExpr>> {
    let mut args = vec![Arc::clone(base)];
    args.extend(path.iter().map(|name| {
        Arc::new(Literal::new(ScalarValue::Utf8(Some((*name).to_string()))))
            as Arc<dyn PhysicalExpr>
    }));
    Ok(Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(ScalarUDF::from(GetFieldFunc::new())),
        args,
        schema,
        Arc::clone(config),
    )?))
}

/// Builds a Variant column from separately read `metadata`, `value` and
/// `typed_value` columns.
#[derive(Debug, Clone, Eq)]
struct VariantFromPartsExpr {
    metadata: Arc<dyn PhysicalExpr>,
    value: Option<Arc<dyn PhysicalExpr>>,
    typed_value: Option<Arc<dyn PhysicalExpr>>,
}

impl PartialEq for VariantFromPartsExpr {
    fn eq(&self, other: &Self) -> bool {
        self.metadata.eq(&other.metadata)
            && self.value == other.value
            && self.typed_value == other.typed_value
    }
}

impl Hash for VariantFromPartsExpr {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.metadata.hash(state);
        self.value.hash(state);
        self.typed_value.hash(state);
    }
}

impl VariantFromPartsExpr {
    fn new(
        metadata: Arc<dyn PhysicalExpr>,
        value: Option<Arc<dyn PhysicalExpr>>,
        typed_value: Option<Arc<dyn PhysicalExpr>>,
    ) -> Self {
        Self {
            metadata,
            value,
            typed_value,
        }
    }

    fn parts(&self) -> impl Iterator<Item = (&'static str, &Arc<dyn PhysicalExpr>)> {
        std::iter::once(("metadata", &self.metadata))
            .chain(self.value.as_ref().map(|e| ("value", e)))
            .chain(self.typed_value.as_ref().map(|e| ("typed_value", e)))
    }

    fn fields(&self, schema: &Schema) -> Result<Fields> {
        self.parts()
            .map(|(name, e)| Ok(Field::new(name, e.data_type(schema)?, true)))
            .collect()
    }
}

impl Display for VariantFromPartsExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "variant_from_parts(")?;
        for (i, (_, e)) in self.parts().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{e}")?;
        }
        write!(f, ")")
    }
}

impl PhysicalExpr for VariantFromPartsExpr {
    fn data_type(&self, schema: &Schema) -> Result<DataType> {
        Ok(DataType::Struct(self.fields(schema)?))
    }

    fn nullable(&self, _schema: &Schema) -> Result<bool> {
        Ok(true)
    }

    fn return_field(&self, schema: &Schema) -> Result<FieldRef> {
        Ok(Arc::new(
            Field::new("", self.data_type(schema)?, true).with_extension_type(VariantType),
        ))
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let fields = self.fields(batch.schema_ref())?;
        let arrays = self
            .parts()
            .map(|(_, e)| e.evaluate(batch)?.into_array(batch.num_rows()))
            .collect::<Result<Vec<ArrayRef>>>()?;
        // A row is a SQL NULL when the Variant itself is NULL (`get_field`
        // propagates the parent's nulls into `metadata`) or when the field is
        // missing: both `value` and `typed_value` are NULL. At the top level
        // the latter would otherwise mean a Variant null.
        let mut nulls = arrays[0].logical_nulls();
        if arrays.len() > 1 {
            let present = arrays[1..].iter().map(|a| a.logical_nulls()).try_fold(
                None::<BooleanBuffer>,
                |acc, n| {
                    let n = n?;
                    Some(Some(match acc {
                        None => n.inner().clone(),
                        Some(acc) => &acc | n.inner(),
                    }))
                },
            );
            // `None` here means some part has no nulls, so every row is present.
            if let Some(Some(present)) = present {
                nulls = NullBuffer::union(nulls.as_ref(), Some(&NullBuffer::new(present)));
            }
        }
        Ok(ColumnarValue::Array(Arc::new(StructArray::try_new(
            fields, arrays, nulls,
        )?)))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        self.parts().map(|(_, e)| e).collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let mut children = children.into_iter();
        let metadata = children.next().expect("metadata child");
        let value = self.value.as_ref().map(|_| children.next().expect("value"));
        let typed_value = self
            .typed_value
            .as_ref()
            .map(|_| children.next().expect("typed_value"));
        Ok(Arc::new(Self::new(metadata, value, typed_value)))
    }

    fn fmt_sql(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}
