use serde_json::{Value, json};
use switchyard_protocol::ModelId;

use crate::decision_wire::{WireDecisionAnswer, WireDecisionKind};
use crate::engine::TranslationEngine;
use crate::error::TranslationError;
use crate::format::WireFormat;
use crate::policy::{PreservationPolicy, TranslationPolicy};
use crate::util::prepare_request_for_target;

const OPENAI: WireFormat = WireFormat::OpenAiDecisions;
const TYPESAFE: WireFormat = WireFormat::TypesafeSystemOne;
const GEMINI: WireFormat = WireFormat::GeminiDecisions;

// Replays nothing from the source body, so assertions see what the normalized IR re-encodes.
fn rebuilt() -> TranslationPolicy {
    TranslationPolicy {
        preservation: PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    }
}

fn openai_request() -> Value {
    json!({
        "model": "openai/gpt-6-luna-decisions",
        "input": "The package arrived with a broken screen. I want my money back.",
        "questions": [
            {"type": "predicate", "name": "damaged", "instructions": "Does the customer report a damaged item?"},
            {
                "type": "choice", "name": "queue", "instructions": "Which team should handle this ticket?",
                "choices": [
                    {"value": "billing", "description": "Refunds and payments"},
                    {"value": "shipping", "description": "Delivery and damaged items"}
                ]
            },
            {
                "type": "score", "name": "urgency", "instructions": "How urgent is this ticket?",
                "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}]
            }
        ],
        "providerOptions": {"gateway": {"zeroDataRetention": true}}
    })
}

fn openai_response() -> Value {
    json!({
        "model": "openai/gpt-6-luna-decisions",
        "answers": [
            {"type": "predicate", "name": "damaged", "probability": 0.95},
            {
                "type": "choice", "name": "queue", "choice": "shipping", "confidence": 0.81,
                "probabilities": [
                    {"value": "billing", "probability": 0.19},
                    {"value": "shipping", "probability": 0.81}
                ]
            },
            {
                "type": "score", "name": "urgency", "score": 1.3, "confidence": 0.62,
                "probabilities": [
                    {"value": 0, "label": "low", "probability": 0.08},
                    {"value": 1, "label": "medium", "probability": 0.54},
                    {"value": 2, "label": "high", "probability": 0.38}
                ]
            }
        ],
        "usage": {"input_tokens": 96, "output_tokens": 0, "total_tokens": 96}
    })
}

fn typesafe_request() -> Value {
    json!({
        "model": "typesafe-ai/jev",
        "state": "I was charged twice for my subscription.",
        "questions": {
            "refund": {
                "type": "noul",
                "instructions": "Is the customer asking for money back?",
                "criteria": {"true": "asks for a refund", "false": "does not"}
            },
            "department": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"billing": "Charges and refunds", "technical": "Bugs and outages"}
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["low", "high"]
            }
        },
        "providerOptions": {"gateway": {"only": ["typesafe-ai"]}}
    })
}

fn typesafe_response() -> Value {
    json!({
        "model": "typesafe-ai/jev",
        "answers": {
            "refund": {"type": "noul", "noul": 0.98},
            "department": {
                "type": "choice", "choice": "billing", "confidence": 0.9,
                "probabilities": {"billing": 0.9, "technical": 0.1}
            },
            "urgency": {
                "type": "score", "score": 0.7, "confidence": 0.5,
                "probabilities": {"0": 0.3, "1": 0.7},
                "legend": {"0": "low", "1": "high"}
            }
        },
        "usage": {"input_tokens": 275, "output_tokens": 20}
    })
}

fn gemini_request() -> Value {
    json!({
        "model": "gemini-decision-2",
        "input": "I was charged twice for my subscription.",
        "questions": {
            "refund": {
                "type": "noul",
                "instructions": "Is the customer asking for money back?",
                "criteria": {"true": "asks for a refund", "false": "does not"}
            },
            "department": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"billing": "Charges and refunds", "technical": "Bugs and outages"}
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["low", "high"]
            }
        },
        "providerOptions": {"gateway": {"only": ["google"]}}
    })
}

fn gemini_response() -> Value {
    json!({
        "model": "gemini-decision-2",
        "answers": {
            "refund": {"type": "noul", "noul": 0.98},
            "department": {
                "type": "choice", "choice": "billing", "confidence": 0.9,
                "probabilities": {"billing": 0.9, "technical": 0.1}
            },
            "urgency": {
                "type": "score", "score": 0.7, "confidence": 0.5,
                "probabilities": {"0": 0.3, "1": 0.7},
                "legend": {"0": "low", "1": "high"}
            }
        },
        "usage": {
            "total_input_tokens": 275,
            "total_output_tokens": 20,
            "total_tokens": 295
        }
    })
}

#[test]
fn openai_request_decodes_questions_and_input() {
    let engine = TranslationEngine::default();
    let decoded = engine
        .decode_request(OPENAI, &openai_request(), &TranslationPolicy::default())
        .unwrap()
        .request;

    assert_eq!(
        decoded.model.as_deref(),
        Some("openai/gpt-6-luna-decisions")
    );
    assert_eq!(
        decoded.messages[0].text_content("\n").as_deref(),
        Some("The package arrived with a broken screen. I want my money back.")
    );
    let questions = decoded.decision.unwrap().questions;
    assert_eq!(questions.len(), 3);
    assert_eq!(questions[0].name.as_deref(), Some("damaged"));
    assert!(matches!(
        questions[0].kind,
        WireDecisionKind::Boolean { .. }
    ));
    assert!(
        matches!(&questions[1].kind, WireDecisionKind::Choice { choices } if choices.len() == 2)
    );
    assert!(matches!(&questions[2].kind, WireDecisionKind::Score { levels } if levels.len() == 3));
}

#[test]
fn same_format_replays_the_exact_body_with_the_routed_model() {
    let engine = TranslationEngine::default();
    for (format, body) in [
        (OPENAI, openai_request()),
        (TYPESAFE, typesafe_request()),
        (GEMINI, gemini_request()),
    ] {
        let policy = TranslationPolicy::default();
        let mut request = engine
            .decode_request(format, &body, &policy)
            .unwrap()
            .request;
        prepare_request_for_target(&mut request, &ModelId::from("vendor/routed"), None);
        let encoded = engine
            .encode_request(format, &request, &policy)
            .unwrap()
            .body;

        let mut expected = body;
        expected["model"] = json!("vendor/routed");
        assert_eq!(encoded, expected, "{format}");
    }
}

#[test]
fn requests_round_trip_through_the_neutral_ir() {
    let engine = TranslationEngine::default();
    for (format, body) in [
        (OPENAI, openai_request()),
        (TYPESAFE, typesafe_request()),
        (GEMINI, gemini_request()),
    ] {
        let request = engine
            .decode_request(format, &body, &rebuilt())
            .unwrap()
            .request;
        let encoded = engine
            .encode_request(format, &request, &rebuilt())
            .unwrap()
            .body;
        assert_eq!(encoded, body, "{format}");
    }
}

#[test]
fn responses_round_trip_through_the_neutral_ir() {
    let engine = TranslationEngine::default();
    for (format, body) in [
        (OPENAI, openai_response()),
        (TYPESAFE, typesafe_response()),
        (GEMINI, gemini_response()),
    ] {
        let response = engine
            .decode_response(format, &body, &rebuilt())
            .unwrap()
            .response;
        let encoded = engine
            .encode_response(format, &response, &rebuilt())
            .unwrap()
            .body;
        // TypeSafe's wire fills confidence and legend, so compare answers rather than usage totals.
        assert_eq!(encoded["answers"], body["answers"], "{format}");
        assert_eq!(encoded["model"], body["model"], "{format}");
    }
}

#[test]
fn openai_request_translates_to_system_one() {
    let engine = TranslationEngine::default();
    let body = engine
        .translate_request(OPENAI, TYPESAFE, &openai_request(), &rebuilt())
        .unwrap()
        .body;

    assert_eq!(
        body["state"],
        "The package arrived with a broken screen. I want my money back."
    );
    assert_eq!(body["questions"]["damaged"]["type"], "noul");
    assert_eq!(
        body["questions"]["queue"]["criteria"],
        json!({"billing": "Refunds and payments", "shipping": "Delivery and damaged items"})
    );
    assert_eq!(
        body["questions"]["urgency"]["criteria"],
        json!(["low", "medium", "high"])
    );
    // Gateway options pass through to the upstream untouched.
    assert_eq!(body["providerOptions"], openai_request()["providerOptions"]);
}

#[test]
fn system_one_request_translates_to_openai() {
    let engine = TranslationEngine::default();
    let body = engine
        .translate_request(TYPESAFE, OPENAI, &typesafe_request(), &rebuilt())
        .unwrap()
        .body;

    assert_eq!(body["input"], "I was charged twice for my subscription.");
    assert_eq!(body["questions"][0]["type"], "predicate");
    assert_eq!(body["questions"][0]["name"], "refund");
    assert_eq!(body["questions"][1]["choices"][1]["value"], "technical");
    assert_eq!(body["questions"][2]["levels"][1]["label"], "high");
}

#[test]
fn system_one_response_translates_to_openai() {
    let engine = TranslationEngine::default();
    let body = engine
        .translate_response(TYPESAFE, OPENAI, &typesafe_response(), &rebuilt())
        .unwrap()
        .body;

    assert_eq!(
        body["answers"][0],
        json!({"type": "predicate", "name": "refund", "probability": 0.98})
    );
    assert_eq!(
        body["answers"][2]["probabilities"][1],
        json!({"value": 1, "label": "high", "probability": 0.7})
    );
    assert_eq!(
        body["usage"],
        json!({"input_tokens": 275, "output_tokens": 20, "total_tokens": 295})
    );
}

#[test]
fn refused_noul_decodes_as_refusal_and_encodes_back() {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "typesafe-ai/jev",
        "answers": {"refund": {"type": "noul", "noul": 0, "refused": true}},
    });
    let response = engine
        .decode_response(TYPESAFE, &body, &rebuilt())
        .unwrap()
        .response;
    assert_eq!(
        response.decisions.as_ref().unwrap()[0].answer,
        WireDecisionAnswer::Refusal
    );

    let encoded = engine
        .encode_response(TYPESAFE, &response, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(encoded["answers"], body["answers"]);
    let openai = engine
        .encode_response(OPENAI, &response, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(
        openai["answers"][0],
        json!({"type": "refusal", "name": "refund"})
    );
}

#[test]
fn unnamed_questions_are_keyed_by_position_for_system_one() {
    let engine = TranslationEngine::default();
    let body = json!({
        "input": "hi",
        "questions": [{"type": "predicate", "instructions": "Is it a greeting?"}]
    });
    let encoded = engine
        .translate_request(OPENAI, TYPESAFE, &body, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(encoded["questions"]["0"]["type"], "noul");
}

#[test]
fn unknown_question_type_is_rejected_with_the_field_path() {
    let engine = TranslationEngine::default();
    let body = json!({"state": "x", "questions": {"q": {"type": "maybe", "instructions": "?"}}});
    let error = engine
        .decode_request(TYPESAFE, &body, &rebuilt())
        .unwrap_err();
    assert!(
        matches!(&error, TranslationError::InvalidValue { path, .. } if path == "$.questions.q.type"),
        "{error}"
    );
}

#[test]
fn decision_and_conversation_formats_do_not_translate() {
    let engine = TranslationEngine::default();
    let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    for (source, target, body) in [
        (WireFormat::OpenAiChat, OPENAI, chat.clone()),
        (WireFormat::OpenAiChat, TYPESAFE, chat.clone()),
        (WireFormat::OpenAiChat, GEMINI, chat),
        (OPENAI, WireFormat::OpenAiChat, openai_request()),
        (TYPESAFE, WireFormat::AnthropicMessages, typesafe_request()),
        (GEMINI, WireFormat::OpenAiChat, gemini_request()),
    ] {
        let error = engine
            .translate_request(source, target, &body, &rebuilt())
            .unwrap_err();
        assert!(
            matches!(error, TranslationError::UnsupportedTranslation { .. }),
            "{source} -> {target}"
        );
    }

    let decoded = engine
        .decode_request(OPENAI, &openai_request(), &rebuilt())
        .unwrap()
        .request;
    let error = engine
        .encode_request(WireFormat::OpenAiChat, &decoded, &rebuilt())
        .unwrap_err();
    assert!(matches!(
        error,
        TranslationError::UnsupportedTranslation { .. }
    ));

    let response = engine
        .decode_response(OPENAI, &openai_response(), &rebuilt())
        .unwrap()
        .response;
    let error = engine
        .encode_response(WireFormat::AnthropicMessages, &response, &rebuilt())
        .unwrap_err();
    assert!(matches!(
        error,
        TranslationError::UnsupportedTranslation { .. }
    ));
}

#[test]
fn images_survive_openai_decisions_input() {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "openai/gpt-6-luna-decisions",
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Inspect the product in this photo."},
                {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"}
            ]
        }],
        "questions": [{"type": "predicate", "name": "visible_damage", "instructions": "Does the product have visible damage?"}]
    });
    let request = engine
        .decode_request(OPENAI, &body, &rebuilt())
        .unwrap()
        .request;
    let encoded = engine
        .encode_request(OPENAI, &request, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(encoded["input"], body["input"]);

    // System One takes one text `state`, so an image cannot be carried.
    assert!(
        engine
            .translate_request(OPENAI, TYPESAFE, &body, &rebuilt())
            .is_err()
    );
}

#[test]
fn only_documented_gateway_fields_cross_formats() {
    let engine = TranslationEngine::default();
    let mut body = openai_request();
    body["safety_identifier"] = json!("user-1");
    body["unrelated"] = json!(true);

    let typesafe = engine
        .translate_request(OPENAI, TYPESAFE, &body, &rebuilt())
        .unwrap()
        .body;
    assert!(typesafe.get("providerOptions").is_some());
    assert!(typesafe.get("safety_identifier").is_none());
    assert!(typesafe.get("unrelated").is_none());

    let openai = engine
        .translate_request(OPENAI, OPENAI, &body, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(openai["safety_identifier"], "user-1");
}

#[test]
fn lossy_conversions_are_reported_and_a_strict_policy_refuses_them() {
    let engine = TranslationEngine::default();
    let strict = TranslationPolicy {
        lossy_conversion_policy: crate::policy::LossyConversionPolicy::Reject,
        ..rebuilt()
    };

    // The criteria of a noul have no OpenAI predicate equivalent.
    let output = engine
        .translate_request(TYPESAFE, OPENAI, &typesafe_request(), &rebuilt())
        .unwrap();
    assert!(!output.diagnostics.is_empty());
    assert!(matches!(
        engine.translate_request(TYPESAFE, OPENAI, &typesafe_request(), &strict),
        Err(TranslationError::LossyConversion(_))
    ));

    let described = json!({
        "input": "x",
        "questions": [{"type": "score", "name": "s", "instructions": "?", "levels": [{"label": "a", "description": "b"}, {"label": "c"}]}]
    });
    let output = engine
        .translate_request(OPENAI, TYPESAFE, &described, &rebuilt())
        .unwrap();
    assert_eq!(
        output.body["questions"]["s"]["criteria"],
        json!(["a: b", "c"])
    );
    assert_eq!(output.diagnostics.len(), 1);
}

#[test]
fn duplicate_system_one_keys_are_rejected_instead_of_overwritten() {
    let engine = TranslationEngine::default();
    let body = json!({
        "input": "x",
        "questions": [
            {"type": "predicate", "instructions": "first, unnamed so keyed 0"},
            {"type": "predicate", "name": "0", "instructions": "second, named 0"}
        ]
    });
    let error = engine
        .translate_request(OPENAI, TYPESAFE, &body, &rebuilt())
        .unwrap_err();
    assert!(
        matches!(error, TranslationError::InvalidValue { .. }),
        "{error}"
    );
}

#[test]
fn a_choice_without_a_description_describes_itself_for_system_one() {
    let engine = TranslationEngine::default();
    let body = json!({
        "input": "x",
        "questions": [{
            "type": "choice", "name": "q", "instructions": "?",
            "choices": [{"value": "billing", "description": "Charges"}, {"value": "technical"}]
        }]
    });
    let encoded = engine
        .translate_request(OPENAI, TYPESAFE, &body, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(
        encoded["questions"]["q"]["criteria"],
        json!({"billing": "Charges", "technical": "technical"})
    );
}

#[test]
fn gemini_response_usage_round_trips_exact_token_fields() {
    let engine = TranslationEngine::default();
    let decoded = engine
        .decode_response(GEMINI, &gemini_response(), &rebuilt())
        .unwrap()
        .response;
    assert_eq!(decoded.usage.input_tokens, Some(275));
    assert_eq!(decoded.usage.output_tokens, Some(20));
    assert_eq!(decoded.usage.total_tokens, Some(295));

    let encoded = engine
        .encode_response(GEMINI, &decoded, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(encoded, gemini_response());
}

#[test]
fn gemini_and_openai_cross_translate_requests_and_responses() {
    let engine = TranslationEngine::default();

    // OpenAI -> Gemini request
    let to_gemini = engine
        .translate_request(OPENAI, GEMINI, &openai_request(), &rebuilt())
        .unwrap()
        .body;
    assert_eq!(
        to_gemini["input"],
        "The package arrived with a broken screen. I want my money back."
    );
    assert_eq!(to_gemini["questions"]["damaged"]["type"], "noul");
    assert_eq!(
        to_gemini["questions"]["queue"]["criteria"],
        json!({"billing": "Refunds and payments", "shipping": "Delivery and damaged items"})
    );
    assert_eq!(
        to_gemini["questions"]["urgency"]["criteria"],
        json!(["low", "medium", "high"])
    );
    assert_eq!(
        to_gemini["providerOptions"],
        openai_request()["providerOptions"]
    );

    // Gemini -> OpenAI request
    let to_openai = engine
        .translate_request(GEMINI, OPENAI, &gemini_request(), &rebuilt())
        .unwrap();
    assert_eq!(
        to_openai.body["input"],
        "I was charged twice for my subscription."
    );
    assert_eq!(to_openai.body["questions"][0]["type"], "predicate");
    assert_eq!(to_openai.body["questions"][0]["name"], "refund");
    assert_eq!(
        to_openai.body["questions"][1]["choices"][1]["value"],
        "technical"
    );
    assert_eq!(to_openai.body["questions"][2]["levels"][1]["label"], "high");
    // Noul criteria have no OpenAI predicate equivalent, so a lossy diagnostic is emitted.
    assert!(!to_openai.diagnostics.is_empty());

    // OpenAI -> Gemini response
    let resp_to_gemini = engine
        .translate_response(OPENAI, GEMINI, &openai_response(), &rebuilt())
        .unwrap()
        .body;
    assert_eq!(
        resp_to_gemini["answers"]["damaged"],
        json!({"type": "noul", "noul": 0.95})
    );
    assert_eq!(
        resp_to_gemini["answers"]["urgency"]["legend"],
        json!({"0": "low", "1": "medium", "2": "high"})
    );
    assert_eq!(
        resp_to_gemini["usage"],
        json!({"total_input_tokens": 96, "total_output_tokens": 0, "total_tokens": 96})
    );

    // Gemini -> OpenAI response
    let resp_to_openai = engine
        .translate_response(GEMINI, OPENAI, &gemini_response(), &rebuilt())
        .unwrap()
        .body;
    assert_eq!(
        resp_to_openai["answers"][0],
        json!({"type": "predicate", "name": "refund", "probability": 0.98})
    );
    assert_eq!(
        resp_to_openai["answers"][2]["probabilities"][1],
        json!({"value": 1, "label": "high", "probability": 0.7})
    );
    assert_eq!(
        resp_to_openai["usage"],
        json!({"input_tokens": 275, "output_tokens": 20, "total_tokens": 295})
    );
}

#[test]
fn gemini_and_system_one_cross_translate_requests_and_responses() {
    let engine = TranslationEngine::default();

    // Gemini -> TypeSafe request (preserves noul criteria losslessly; input -> state)
    let to_typesafe = engine
        .translate_request(GEMINI, TYPESAFE, &gemini_request(), &rebuilt())
        .unwrap();
    assert!(to_typesafe.diagnostics.is_empty());
    assert_eq!(to_typesafe.body["state"], gemini_request()["input"]);
    assert_eq!(to_typesafe.body["questions"], gemini_request()["questions"]);
    assert!(to_typesafe.body.get("input").is_none());

    // TypeSafe -> Gemini request (preserves noul criteria losslessly; state -> input)
    let to_gemini = engine
        .translate_request(TYPESAFE, GEMINI, &typesafe_request(), &rebuilt())
        .unwrap();
    assert!(to_gemini.diagnostics.is_empty());
    assert_eq!(to_gemini.body["input"], typesafe_request()["state"]);
    assert_eq!(to_gemini.body["questions"], typesafe_request()["questions"]);
    assert!(to_gemini.body.get("state").is_none());

    // Gemini -> TypeSafe response
    let resp_to_typesafe = engine
        .translate_response(GEMINI, TYPESAFE, &gemini_response(), &rebuilt())
        .unwrap()
        .body;
    assert_eq!(resp_to_typesafe["answers"], gemini_response()["answers"]);
    assert_eq!(
        resp_to_typesafe["usage"],
        json!({"input_tokens": 275, "output_tokens": 20})
    );

    // TypeSafe -> Gemini response
    let resp_to_gemini = engine
        .translate_response(TYPESAFE, GEMINI, &typesafe_response(), &rebuilt())
        .unwrap()
        .body;
    assert_eq!(resp_to_gemini["answers"], typesafe_response()["answers"]);
    assert_eq!(
        resp_to_gemini["usage"],
        json!({"total_input_tokens": 275, "total_output_tokens": 20, "total_tokens": 295})
    );
}

#[test]
fn gemini_usage_handles_input_only_and_refused_noul() {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gemini-decision-2",
        "answers": {"refund": {"type": "noul", "noul": 0, "refused": true}},
        "usage": {"total_input_tokens": 120}
    });
    let decoded = engine
        .decode_response(GEMINI, &body, &rebuilt())
        .unwrap()
        .response;
    assert_eq!(
        decoded.decisions.as_ref().unwrap()[0].answer,
        WireDecisionAnswer::Refusal
    );
    assert_eq!(decoded.usage.input_tokens, Some(120));
    assert_eq!(decoded.usage.output_tokens, None);
    assert_eq!(decoded.usage.total_tokens, None);

    let to_openai = engine
        .encode_response(OPENAI, &decoded, &rebuilt())
        .unwrap()
        .body;
    assert_eq!(
        to_openai["answers"][0],
        json!({"type": "refusal", "name": "refund"})
    );
    assert_eq!(
        to_openai["usage"],
        json!({"input_tokens": 120, "output_tokens": 0, "total_tokens": 120})
    );
}

#[test]
fn gemini_rejects_images_and_duplicate_keys() {
    let engine = TranslationEngine::default();
    let image_req = json!({
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Inspect"},
                {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
            ]
        }],
        "questions": [{"type": "predicate", "name": "ok", "instructions": "Is it ok?"}]
    });
    assert!(
        engine
            .translate_request(OPENAI, GEMINI, &image_req, &rebuilt())
            .is_err()
    );

    let dup_req = json!({
        "input": "x",
        "questions": [
            {"type": "predicate", "instructions": "first"},
            {"type": "predicate", "name": "0", "instructions": "second"}
        ]
    });
    assert!(matches!(
        engine.translate_request(OPENAI, GEMINI, &dup_req, &rebuilt()),
        Err(TranslationError::InvalidValue { .. })
    ));
}
