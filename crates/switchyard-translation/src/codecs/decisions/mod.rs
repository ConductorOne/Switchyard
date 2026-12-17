// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffered codecs for decision APIs, which answer typed questions about shared input.
//!
//! All decision formats map to [`LlmRequest::decision`] and
//! [`AggLlmResponse::decisions`](crate::llm::AggLlmResponse::decisions), so they translate to
//! each other. None translates to a conversation format, because a chat model
//! returns text, not typed answers.

mod gemini;
mod openai;
mod typesafe;

pub use gemini::GeminiDecisionsCodec;
pub use openai::OpenAiDecisionsCodec;
pub use typesafe::TypesafeSystemOneCodec;

use serde_json::{Map, Value, json};

use crate::decision_wire::{
    NamedWireDecisionAnswer, WireDecisionAnswer, WireDecisionChoice, WireDecisionKind,
    WireDecisionLevel, WireDecisionProbability, WireDecisionQuestion,
};
use crate::diagnostic::TranslationDiagnostic;
use crate::error::{Result, TranslationError};
use crate::llm::{ContentBlock, LlmRequest, Message, Role, Usage};
use crate::policy::TranslationPolicy;
use crate::util::{object, push_lossy};

fn invalid(path: &str, message: impl Into<String>) -> TranslationError {
    TranslationError::InvalidValue {
        path: path.to_string(),
        message: message.into(),
    }
}

fn required_str<'a>(object: &'a Map<String, Value>, key: &str, path: &str) -> Result<&'a str> {
    object
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| TranslationError::InvalidType {
            path: format!("{path}.{key}"),
            expected: "string",
        })
}

fn optional_str(object: &Map<String, Value>, key: &str) -> Option<String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

fn required_array<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<&'a Vec<Value>> {
    object
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| TranslationError::InvalidType {
            path: format!("{path}.{key}"),
            expected: "array",
        })
}

fn required_f64(object: &Map<String, Value>, key: &str, path: &str) -> Result<f64> {
    object
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| TranslationError::InvalidType {
            path: format!("{path}.{key}"),
            expected: "number",
        })
}

// Wire token counts are not named the same across providers, so each codec reads its own.
fn decode_usage(usage: Option<&Value>) -> Usage {
    let field = |key: &str| {
        usage
            .and_then(|usage| usage.get(key))
            .and_then(Value::as_u64)
    };
    Usage {
        input_tokens: field("input_tokens"),
        output_tokens: field("output_tokens"),
        total_tokens: field("total_tokens"),
        ..Usage::default()
    }
}

fn encode_usage(usage: &Usage, with_total: bool) -> Option<Value> {
    if usage.input_tokens.is_none() && usage.output_tokens.is_none() {
        return None;
    }
    let mut body = json!({
        "input_tokens": usage.input_tokens.unwrap_or(0),
        "output_tokens": usage.output_tokens.unwrap_or(0),
    });
    if with_total {
        let total = usage
            .total_tokens
            .unwrap_or(usage.input_tokens.unwrap_or(0) + usage.output_tokens.unwrap_or(0));
        body["total_tokens"] = json!(total);
    }
    Some(body)
}

// Copies only fields the target wire documents. Another format's fields could be rejected upstream.
fn copy_extensions(
    body: &mut Map<String, Value>,
    extensions: &Map<String, Value>,
    allowed: &[&str],
) {
    for key in allowed {
        if let Some(value) = extensions.get(*key) {
            body.entry((*key).to_string())
                .or_insert_with(|| value.clone());
        }
    }
}

// The System One wire keys answers and questions by name, so a repeated key would drop one.
fn insert_unique(
    map: &mut Map<String, Value>,
    key: String,
    value: Value,
    path: &str,
) -> Result<()> {
    if map.contains_key(&key) {
        return Err(invalid(path, format!("duplicate name {key:?}")));
    }
    map.insert(key, value);
    Ok(())
}

// A decision request must carry questions, or its codec produced the wrong IR.
fn require_decision(request: &LlmRequest, format: &str) -> Result<()> {
    if request.decision.is_none() {
        return Err(TranslationError::Other(format!(
            "{format} requests need decision questions; this request has none"
        )));
    }
    Ok(())
}

fn decode_text_field(value: Option<&Value>) -> Vec<Message> {
    match value {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) => vec![Message::text(Role::User, text.clone())],
        // Structured input is shared as its JSON text, which is also how a model reads it.
        Some(other) => vec![Message::text(Role::User, other.to_string())],
    }
}

fn encode_text_input(request: &LlmRequest, field_label: &str) -> Result<String> {
    let mut parts = Vec::new();
    for message in &request.messages {
        for block in &message.content {
            match block {
                ContentBlock::Text { text } => parts.push(text.as_str()),
                _ => {
                    return Err(TranslationError::Other(format!(
                        "{field_label} supports only text"
                    )));
                }
            }
        }
    }
    Ok(parts.join("\n"))
}

// Reports what keyed decision wires (System One / Gemini Decisions) cannot express,
// so a strict policy can refuse the request.
fn warn_lossy_keyed_request(
    request: &LlmRequest,
    policy: &TranslationPolicy,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    provider_label: &str,
    input_field: &str,
) -> Result<()> {
    if request.messages.len() > 1 {
        push_lossy(
            diagnostics,
            policy,
            format!(
                "{provider_label} takes one `{input_field}`; the input messages were joined with newlines"
            ),
        )?;
    }
    for question in request
        .decision
        .iter()
        .flat_map(|decision| &decision.questions)
    {
        match &question.kind {
            WireDecisionKind::Choice { choices }
                if choices.iter().any(|choice| !choice.value.is_string()) =>
            {
                push_lossy(
                    diagnostics,
                    policy,
                    format!(
                        "{provider_label} choice values are object keys; non-string values became strings"
                    ),
                )?;
            }
            WireDecisionKind::Score { levels }
                if levels.iter().any(|level| level.description.is_some()) =>
            {
                push_lossy(
                    diagnostics,
                    policy,
                    format!(
                        "{provider_label} levels are single strings; descriptions were joined to their labels"
                    ),
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}

// Probability maps are keyed by choice value, or by level index for a score.
fn key_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn decode_keyed_question(name: &str, question: &Value) -> Result<WireDecisionQuestion> {
    let path = format!("$.questions.{name}");
    let question = object(question, &path)?;
    let criteria = question.get("criteria");
    let kind = match required_str(question, "type", &path)? {
        "noul" => WireDecisionKind::Boolean {
            true_case: criteria
                .and_then(|criteria| criteria.get("true"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            false_case: criteria
                .and_then(|criteria| criteria.get("false"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        },
        "choice" => WireDecisionKind::Choice {
            choices: criteria
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    invalid(
                        &format!("{path}.criteria"),
                        "choice needs a criteria object",
                    )
                })?
                .iter()
                .map(|(value, description)| WireDecisionChoice {
                    value: json!(value),
                    description: description.as_str().map(ToOwned::to_owned),
                })
                .collect(),
        },
        "score" => WireDecisionKind::Score {
            levels: criteria
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    invalid(&format!("{path}.criteria"), "score needs a criteria array")
                })?
                .iter()
                .map(|label| {
                    label
                        .as_str()
                        .map(|label| WireDecisionLevel {
                            label: label.to_string(),
                            description: None,
                        })
                        .ok_or_else(|| {
                            invalid(&format!("{path}.criteria"), "levels must be strings")
                        })
                })
                .collect::<Result<_>>()?,
        },
        other => {
            return Err(invalid(
                &format!("{path}.type"),
                format!("expected one of 'noul', 'choice', 'score'; got {other:?}"),
            ));
        }
    };
    Ok(WireDecisionQuestion {
        name: Some(name.to_string()),
        instructions: required_str(question, "instructions", &path)?.to_string(),
        kind,
    })
}

fn encode_keyed_question(question: &WireDecisionQuestion) -> Value {
    let mut body = Map::new();
    body.insert(
        "type".to_string(),
        json!(match question.kind {
            WireDecisionKind::Boolean { .. } => "noul",
            WireDecisionKind::Choice { .. } => "choice",
            WireDecisionKind::Score { .. } => "score",
        }),
    );
    body.insert("instructions".to_string(), json!(question.instructions));
    match &question.kind {
        WireDecisionKind::Boolean {
            true_case,
            false_case,
        } => {
            let mut criteria = Map::new();
            if let Some(true_case) = true_case {
                criteria.insert("true".to_string(), json!(true_case));
            }
            if let Some(false_case) = false_case {
                criteria.insert("false".to_string(), json!(false_case));
            }
            if !criteria.is_empty() {
                body.insert("criteria".to_string(), Value::Object(criteria));
            }
        }
        WireDecisionKind::Choice { choices } => {
            let criteria = choices
                .iter()
                .map(|choice| {
                    // Keyed choice criteria need a description per choice, so a bare value
                    // describes itself.
                    let key = key_text(&choice.value);
                    let description = choice.description.clone().unwrap_or_else(|| key.clone());
                    (key, json!(description))
                })
                .collect();
            body.insert("criteria".to_string(), Value::Object(criteria));
        }
        WireDecisionKind::Score { levels } => {
            // Keyed score levels are single strings, so a description joins its label.
            let criteria = levels.iter().map(|level| match &level.description {
                Some(description) => json!(format!("{}: {description}", level.label)),
                None => json!(level.label),
            });
            body.insert("criteria".to_string(), Value::Array(criteria.collect()));
        }
    }
    Value::Object(body)
}

fn decode_keyed_probabilities(
    answer: &Map<String, Value>,
    path: &str,
    indexed: bool,
) -> Result<Vec<WireDecisionProbability>> {
    let Some(map) = answer.get("probabilities") else {
        return Ok(Vec::new());
    };
    map.as_object()
        .ok_or_else(|| TranslationError::InvalidType {
            path: format!("{path}.probabilities"),
            expected: "object",
        })?
        .iter()
        .map(|(key, probability)| {
            let value = match key.parse::<u64>() {
                Ok(index) if indexed => json!(index),
                _ => json!(key),
            };
            // A score's legend maps each probability key to its level text.
            let label = answer
                .get("legend")
                .and_then(|legend| legend.get(key))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            Ok(WireDecisionProbability {
                value,
                label,
                probability: probability
                    .as_f64()
                    .ok_or_else(|| TranslationError::InvalidType {
                        path: format!("{path}.probabilities.{key}"),
                        expected: "number",
                    })?,
            })
        })
        .collect()
}

fn decode_keyed_answer(name: &str, answer: &Value) -> Result<NamedWireDecisionAnswer> {
    let path = format!("$.answers.{name}");
    let answer = object(answer, &path)?;
    let confidence = answer.get("confidence").and_then(Value::as_f64);
    // A refused noul is reported as `refused: true` with `noul: 0`, not as its own type.
    let refused = answer.get("refused").and_then(Value::as_bool) == Some(true);
    let decoded = match required_str(answer, "type", &path)? {
        _ if refused => WireDecisionAnswer::Refusal,
        "noul" => WireDecisionAnswer::Boolean {
            probability: required_f64(answer, "noul", &path)?,
        },
        "choice" => WireDecisionAnswer::Choice {
            choice: answer
                .get("choice")
                .cloned()
                .ok_or_else(|| invalid(&path, "missing choice"))?,
            confidence,
            probabilities: decode_keyed_probabilities(answer, &path, false)?,
        },
        "score" => WireDecisionAnswer::Score {
            score: required_f64(answer, "score", &path)?,
            confidence,
            probabilities: decode_keyed_probabilities(answer, &path, true)?,
        },
        "refusal" => WireDecisionAnswer::Refusal,
        other => {
            return Err(invalid(
                &format!("{path}.type"),
                format!("expected one of noul, choice, score, refusal; got {other:?}"),
            ));
        }
    };
    Ok(NamedWireDecisionAnswer {
        name: Some(name.to_string()),
        answer: decoded,
    })
}

fn encode_keyed_probabilities(probabilities: &[WireDecisionProbability]) -> Value {
    Value::Object(
        probabilities
            .iter()
            .map(|item| (key_text(&item.value), json!(item.probability)))
            .collect(),
    )
}

fn encode_keyed_answer(answer: &WireDecisionAnswer) -> Value {
    match answer {
        WireDecisionAnswer::Boolean { probability } => json!({"type": "noul", "noul": probability}),
        WireDecisionAnswer::Choice {
            choice,
            confidence,
            probabilities,
        } => {
            // The wire shape requires both fields, so unavailable values use the documented
            // sentinels: confidence 0 and an empty map.
            json!({
                "type": "choice",
                "choice": choice,
                "confidence": confidence.unwrap_or(0.0),
                "probabilities": encode_keyed_probabilities(probabilities),
            })
        }
        WireDecisionAnswer::Score {
            score,
            confidence,
            probabilities,
        } => {
            let legend: Map<String, Value> = probabilities
                .iter()
                .filter_map(|item| Some((key_text(&item.value), json!(item.label.as_ref()?))))
                .collect();
            json!({
                "type": "score",
                "score": score,
                "confidence": confidence.unwrap_or(0.0),
                "probabilities": encode_keyed_probabilities(probabilities),
                "legend": legend,
            })
        }
        // Only a noul can be refused on this wire, as `refused: true` with `noul: 0`.
        WireDecisionAnswer::Refusal => json!({"type": "noul", "noul": 0, "refused": true}),
    }
}

#[cfg(test)]
mod tests;
