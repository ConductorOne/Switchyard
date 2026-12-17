// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffered codec for the Google Gemini / Vertex AI Decisions API
//! (`POST /v1beta/decisions` and `POST /v1beta1/projects/{project}/locations/{location}/decisions`).
//!
//! Requests carry the input as `input` and the questions as a map keyed by ID (`noul`, `choice`,
//! `score` with `criteria`). Responses carry `answers` keyed by ID and token counts under
//! `usage.total_input_tokens`, `usage.total_output_tokens`, and `usage.total_tokens`.

use serde_json::{Map, Value, json};

use super::{
    copy_extensions, decode_keyed_answer, decode_keyed_question, decode_text_field,
    encode_keyed_answer, encode_keyed_question, encode_text_input, insert_unique, require_decision,
    warn_lossy_keyed_request,
};
use crate::codecs::common::provider_extensions;
use crate::codecs::{
    DecodedRequest, DecodedResponse, EncodedRequest, EncodedResponse, FormatCodec,
};
use crate::decision_wire::WireDecisionRequest;
use crate::error::{Result, TranslationError};
use crate::format::{FormatId, WireFormat};
use crate::llm::{AggLlmResponse, LlmRequest, ProviderExtensions, Usage};
use crate::policy::TranslationPolicy;
use crate::util::{
    capture_request_preservation, capture_response_preservation, embed_preservation,
    exact_preserved_request, exact_preserved_response, object,
};

/// Format codec for Google Gemini / Vertex AI Decisions API payloads.
pub struct GeminiDecisionsCodec;

const REQUEST_FIELDS: &[&str] = &["model", "input", "questions"];
const RESPONSE_FIELDS: &[&str] = &["model", "answers", "usage"];

impl FormatCodec for GeminiDecisionsCodec {
    fn format(&self) -> FormatId {
        WireFormat::GeminiDecisions.into()
    }

    fn decode_request(&self, body: &Value, policy: &TranslationPolicy) -> Result<DecodedRequest> {
        let object = object(body, "$")?;
        let questions = object
            .get("questions")
            .and_then(Value::as_object)
            .ok_or_else(|| TranslationError::InvalidType {
                path: "$.questions".to_string(),
                expected: "object",
            })?
            .iter()
            .map(|(name, question)| decode_keyed_question(name, question))
            .collect::<Result<Vec<_>>>()?;
        let messages = decode_text_field(object.get("input"));
        let request = LlmRequest {
            model: super::optional_str(object, "model").filter(|model| !model.is_empty()),
            messages,
            decision: Some(WireDecisionRequest { questions }),
            extensions: ProviderExtensions {
                fields: provider_extensions(object, REQUEST_FIELDS),
            },
            preservation: capture_request_preservation(WireFormat::GeminiDecisions, body, policy),
            ..LlmRequest::default()
        };
        Ok(DecodedRequest {
            request,
            diagnostics: Vec::new(),
        })
    }

    fn encode_request(
        &self,
        request: &LlmRequest,
        policy: &TranslationPolicy,
    ) -> Result<EncodedRequest> {
        if let Some(body) =
            exact_preserved_request(&request.preservation, WireFormat::GeminiDecisions, policy)
        {
            return Ok(EncodedRequest {
                body,
                diagnostics: Vec::new(),
            });
        }
        require_decision(request, "gemini_decisions")?;
        let mut diagnostics = Vec::new();
        warn_lossy_keyed_request(
            request,
            policy,
            &mut diagnostics,
            "Gemini Decisions",
            "input",
        )?;
        let mut body = Map::new();
        if let Some(model) = &request.model {
            body.insert("model".to_string(), json!(model));
        }
        body.insert(
            "input".to_string(),
            json!(encode_text_input(request, "gemini_decisions input")?),
        );
        let mut questions = Map::new();
        for (index, question) in request
            .decision
            .iter()
            .flat_map(|decision| &decision.questions)
            .enumerate()
        {
            // The wire map needs a key, so an unnamed question is keyed by its position.
            let name = question.name.clone().unwrap_or_else(|| index.to_string());
            insert_unique(
                &mut questions,
                name,
                encode_keyed_question(question),
                "$.questions",
            )?;
        }
        body.insert("questions".to_string(), Value::Object(questions));
        copy_extensions(&mut body, &request.extensions.fields, &["providerOptions"]);
        Ok(EncodedRequest {
            body: embed_preservation(Value::Object(body), &request.preservation, policy),
            diagnostics,
        })
    }

    fn decode_response(&self, body: &Value, policy: &TranslationPolicy) -> Result<DecodedResponse> {
        let object = object(body, "$")?;
        let answers = object
            .get("answers")
            .and_then(Value::as_object)
            .ok_or_else(|| TranslationError::InvalidType {
                path: "$.answers".to_string(),
                expected: "object",
            })?
            .iter()
            .map(|(name, answer)| decode_keyed_answer(name, answer))
            .collect::<Result<Vec<_>>>()?;
        let response = AggLlmResponse {
            model: super::optional_str(object, "model"),
            decisions: Some(answers),
            usage: decode_gemini_usage(object.get("usage")),
            extensions: ProviderExtensions {
                fields: provider_extensions(object, RESPONSE_FIELDS),
            },
            preservation: capture_response_preservation(WireFormat::GeminiDecisions, body, policy),
            ..AggLlmResponse::default()
        };
        Ok(DecodedResponse {
            response,
            diagnostics: Vec::new(),
        })
    }

    fn encode_response(
        &self,
        response: &AggLlmResponse,
        policy: &TranslationPolicy,
    ) -> Result<EncodedResponse> {
        if let Some(body) =
            exact_preserved_response(&response.preservation, WireFormat::GeminiDecisions, policy)
        {
            return Ok(EncodedResponse {
                body,
                diagnostics: Vec::new(),
            });
        }
        let answers = response.decisions.as_ref().ok_or_else(|| {
            TranslationError::Other("gemini_decisions responses need decision answers".to_string())
        })?;
        let mut body = Map::new();
        if let Some(model) = &response.model {
            body.insert("model".to_string(), json!(model));
        }
        let mut named = Map::new();
        for (index, answer) in answers.iter().enumerate() {
            let name = answer.name.clone().unwrap_or_else(|| index.to_string());
            insert_unique(
                &mut named,
                name,
                encode_keyed_answer(&answer.answer),
                "$.answers",
            )?;
        }
        body.insert("answers".to_string(), Value::Object(named));
        if let Some(usage) = encode_gemini_usage(&response.usage) {
            body.insert("usage".to_string(), usage);
        }
        copy_extensions(
            &mut body,
            &response.extensions.fields,
            &["provider_metadata"],
        );
        Ok(EncodedResponse {
            body: embed_preservation(Value::Object(body), &response.preservation, policy),
            diagnostics: Vec::new(),
        })
    }
}

fn decode_gemini_usage(usage: Option<&Value>) -> Usage {
    let field = |key: &str| {
        usage
            .and_then(|usage| usage.get(key))
            .and_then(Value::as_u64)
    };
    Usage {
        input_tokens: field("total_input_tokens"),
        output_tokens: field("total_output_tokens"),
        total_tokens: field("total_tokens"),
        ..Usage::default()
    }
}

fn encode_gemini_usage(usage: &Usage) -> Option<Value> {
    if usage.input_tokens.is_none() && usage.output_tokens.is_none() && usage.total_tokens.is_none()
    {
        return None;
    }
    let input = usage.input_tokens.unwrap_or(0);
    let output = usage.output_tokens.unwrap_or(0);
    let total = usage.total_tokens.unwrap_or(input + output);
    Some(json!({
        "total_input_tokens": input,
        "total_output_tokens": output,
        "total_tokens": total,
    }))
}
