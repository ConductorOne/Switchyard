// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Safe, structured summaries of route-execution failures for telemetry.

use libsy::LibsyError;
use strum_macros::IntoStaticStr;
use switchyard_protocol::{
    LlmClientError, ModelId, ProviderTargetsExhaustedSummary, RoutedCallFailure,
    RoutedCallFailureClass,
};

use crate::RunnerError;

/// Stable class of a terminal route-execution failure.
///
/// This deliberately carries no provider message, response body, or source
/// error. It is suitable for logs and telemetry, not client-facing rendering.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum RouteErrorKind {
    /// The upstream returned a non-success HTTP response.
    UpstreamHttp,
    /// The selected target rejected the request because its context window was exceeded.
    ContextWindowExceeded,
    /// The selected backend is temporarily unavailable.
    TemporarilyUnavailable,
    /// The upstream request timed out.
    Timeout,
    /// The upstream could not be reached or the request could not be sent.
    Transport,
    /// The upstream response could not be decoded or validated.
    InvalidResponse,
    /// Decoding the inbound request failed in translation.
    RequestTranslation,
    /// Encoding the request for the upstream failed in translation.
    RequestEncoding,
    /// Decoding or encoding the response failed in translation.
    ResponseTranslation,
    /// The request cannot be served as supplied.
    InvalidRequest,
    /// The configured route or client cannot serve the request.
    Configuration,
    /// The routing algorithm or driver could not produce an outcome.
    Algorithm,
    /// A failure without a safe, more specific kind.
    Other,
}

impl RouteErrorKind {
    /// Returns the stable telemetry value for this kind.
    pub fn as_str(self) -> &'static str {
        self.into()
    }
}

/// When a terminal failure occurred relative to response delivery.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum RouteErrorPhase {
    /// The route failed before returning a response to its caller.
    BeforeResponse,
    /// A previously returned streaming response failed while it was consumed.
    DuringStream,
}

impl RouteErrorPhase {
    /// Returns the stable telemetry value for this phase.
    pub fn as_str(self) -> &'static str {
        self.into()
    }
}

/// Safe, structured terminal-failure data for routing telemetry.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct RouteErrorSummary {
    /// Stable failure classification.
    pub kind: RouteErrorKind,
    /// Whether the error preceded response delivery or occurred while streaming.
    pub phase: RouteErrorPhase,
    /// Upstream HTTP status, when directly available.
    pub upstream_status: Option<u16>,
    /// Selected target that failed, when the runner knows it.
    pub target: Option<ModelId>,
}

impl RunnerError {
    /// Returns a safe telemetry summary for a failure before response delivery.
    pub fn execution_error_summary(&self) -> RouteErrorSummary {
        match self {
            Self::Algorithm(LibsyError::ClientCall { target, source }) => {
                client_error_summary(source, RouteErrorPhase::BeforeResponse, Some(target))
            }
            Self::Client(source) => {
                client_error_summary(source, RouteErrorPhase::BeforeResponse, None)
            }
            Self::Configuration { .. } => summary(
                RouteErrorKind::Configuration,
                RouteErrorPhase::BeforeResponse,
                None,
                None,
            ),
            Self::UnknownRouteModel(_)
            | Self::IncompatibleCallerFormat(_)
            | Self::AuxiliaryUnsupported => summary(
                RouteErrorKind::InvalidRequest,
                RouteErrorPhase::BeforeResponse,
                None,
                None,
            ),
            Self::Algorithm(_) => summary(
                RouteErrorKind::Algorithm,
                RouteErrorPhase::BeforeResponse,
                None,
                None,
            ),
        }
    }
}

/// Returns a safe telemetry summary for an error yielded by an active response stream.
///
/// `served_model` should be the target recorded on the response before its stream was returned.
pub fn stream_error_summary(
    error: &LlmClientError,
    served_model: Option<&ModelId>,
) -> RouteErrorSummary {
    client_error_summary(error, RouteErrorPhase::DuringStream, served_model)
}

fn client_error_summary(
    error: &LlmClientError,
    phase: RouteErrorPhase,
    target: Option<&ModelId>,
) -> RouteErrorSummary {
    let target = target.or(match error {
        // Context-window errors carry the resolved target model when a caller has not
        // already supplied the route's selected or served target.
        LlmClientError::ContextWindowExceeded { model, .. } => Some(model),
        _ => None,
    });
    let (kind, upstream_status) = match error {
        // A routing host classified this itself. Its class is provider-neutral and
        // already bounded, so it is projected onto the nearest telemetry kind rather
        // than widening this enum, and its bounded provider status is carried through.
        LlmClientError::RoutedCall { failure } => {
            (routed_call_kind(failure), failure.provider_status())
        }
        LlmClientError::UpstreamHttp { status, .. } => {
            (RouteErrorKind::UpstreamHttp, Some(status.as_u16()))
        }
        LlmClientError::ContextWindowExceeded { .. } => {
            (RouteErrorKind::ContextWindowExceeded, None)
        }
        LlmClientError::TemporarilyUnavailable => (RouteErrorKind::TemporarilyUnavailable, None),
        LlmClientError::Timeout { .. } => (RouteErrorKind::Timeout, None),
        LlmClientError::Transport { .. } => (RouteErrorKind::Transport, None),
        LlmClientError::InvalidResponse { .. } => (RouteErrorKind::InvalidResponse, None),
        LlmClientError::RequestTranslation(_) => (RouteErrorKind::RequestTranslation, None),
        LlmClientError::RequestEncoding(_) => (RouteErrorKind::RequestEncoding, None),
        LlmClientError::ResponseTranslation(_) => (RouteErrorKind::ResponseTranslation, None),
        LlmClientError::InvalidRequest { .. } => (RouteErrorKind::InvalidRequest, None),
        LlmClientError::Configuration { .. } => (RouteErrorKind::Configuration, None),
        LlmClientError::Ffi { .. } | LlmClientError::General(_) => (RouteErrorKind::Other, None),
        _ => (RouteErrorKind::Other, None),
    };
    summary(kind, phase, upstream_status, target)
}

/// Projects a provider-neutral routed-call class onto the nearest telemetry kind.
///
/// The routed-call contract classifies more finely than this enum does. Collapsing here
/// keeps `RouteErrorKind` stable while still recording something truthful; the full class
/// remains available on the failure itself.
fn routed_call_kind(failure: &RoutedCallFailure) -> RouteErrorKind {
    // An exhaustion whose every real failure was an overflow is a context-window outcome
    // for the whole logical model; recording it as `Other` would lose the one fact that
    // tells an operator the request needs reshaping rather than the targets need fixing.
    if failure
        .exhausted()
        .is_some_and(ProviderTargetsExhaustedSummary::is_context_window_exhaustion)
    {
        return RouteErrorKind::ContextWindowExceeded;
    }
    match failure.class() {
        RoutedCallFailureClass::ContextWindow => RouteErrorKind::ContextWindowExceeded,
        RoutedCallFailureClass::AttemptTimeout | RoutedCallFailureClass::ProviderTimeout => {
            RouteErrorKind::Timeout
        }
        RoutedCallFailureClass::Transport => RouteErrorKind::Transport,
        RoutedCallFailureClass::InvalidResponse => RouteErrorKind::InvalidResponse,
        RoutedCallFailureClass::Configuration => RouteErrorKind::Configuration,
        RoutedCallFailureClass::TargetIncompatible => RouteErrorKind::InvalidRequest,
        RoutedCallFailureClass::Upstream | RoutedCallFailureClass::ProviderRejected => {
            RouteErrorKind::UpstreamHttp
        }
        _ => RouteErrorKind::Other,
    }
}

fn summary(
    kind: RouteErrorKind,
    phase: RouteErrorPhase,
    upstream_status: Option<u16>,
    target: Option<&ModelId>,
) -> RouteErrorSummary {
    RouteErrorSummary {
        kind,
        phase,
        upstream_status,
        target: target.cloned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchyard_protocol::{RoutedFailureCount, RoutingDisposition};

    /// A host-classified failure keeps its meaning in telemetry: the class projects onto
    /// the nearest kind, and an exhaustion whose every real failure was an overflow is
    /// recorded as a context-window outcome rather than an unclassified one.
    #[test]
    fn routed_call_summaries_keep_their_classification() {
        let direct = |class, status| {
            routed_call_kind(
                &RoutedCallFailure::new(class, RoutingDisposition::NextTarget, None, status)
                    .expect("valid direct failure"),
            )
        };
        assert!(matches!(
            direct(RoutedCallFailureClass::ContextWindow, None),
            RouteErrorKind::ContextWindowExceeded
        ));
        assert!(matches!(
            direct(RoutedCallFailureClass::AttemptTimeout, None),
            RouteErrorKind::Timeout
        ));
        assert!(matches!(
            direct(RoutedCallFailureClass::Upstream, Some(500)),
            RouteErrorKind::UpstreamHttp
        ));
        assert!(matches!(
            direct(RoutedCallFailureClass::PolicyDenied, None),
            RouteErrorKind::Other
        ));

        let exhaustion = |attempted, bypassed, failures| {
            let summary = ProviderTargetsExhaustedSummary::new(attempted, bypassed, failures, None)
                .expect("valid partition");
            routed_call_kind(&RoutedCallFailure::targets_exhausted(summary))
        };
        assert!(matches!(
            exhaustion(
                2,
                0,
                vec![RoutedFailureCount::new(
                    RoutedCallFailureClass::ContextWindow,
                    2
                )]
            ),
            RouteErrorKind::ContextWindowExceeded
        ));
        assert!(matches!(
            exhaustion(
                2,
                0,
                vec![
                    RoutedFailureCount::new(RoutedCallFailureClass::ContextWindow, 1),
                    RoutedFailureCount::new(RoutedCallFailureClass::RateLimit, 1),
                ]
            ),
            RouteErrorKind::Other
        ));
    }

    /// The bounded provider status survives onto the summary, and no provider text does.
    #[test]
    fn routed_call_summary_carries_only_bounded_evidence() {
        let failure = RoutedCallFailure::new(
            RoutedCallFailureClass::Overloaded,
            RoutingDisposition::NextTarget,
            None,
            Some(529),
        )
        .expect("valid direct failure");
        let summary = client_error_summary(
            &LlmClientError::RoutedCall { failure },
            RouteErrorPhase::BeforeResponse,
            None,
        );
        assert_eq!(summary.upstream_status, Some(529));
        assert!(summary.target.is_none());
    }

    const SECRET: &str = "patient name is Jane Doe";

    #[test]
    fn execution_error_summary_keeps_http_status_and_target_without_body() {
        let error = RunnerError::Algorithm(LibsyError::ClientCall {
            target: ModelId::from("strong"),
            source: LlmClientError::UpstreamHttp {
                status: reqwest::StatusCode::SERVICE_UNAVAILABLE,
                body: format!("upstream response: {SECRET}"),
                headers: Box::default(),
            },
        });

        let summary = error.execution_error_summary();

        assert!(matches!(summary.kind, RouteErrorKind::UpstreamHttp));
        assert!(matches!(summary.phase, RouteErrorPhase::BeforeResponse));
        assert_eq!(summary.upstream_status, Some(503));
        assert_eq!(summary.target.as_ref().map(ModelId::as_str), Some("strong"));
        assert!(!format!("{summary:?}").contains(SECRET));
    }

    #[test]
    fn execution_error_summary_reduces_untrusted_messages_to_kinds() {
        let error = RunnerError::Algorithm(LibsyError::AlgorithmError {
            message: SECRET.to_string(),
        });

        let summary = error.execution_error_summary();

        assert!(matches!(summary.kind, RouteErrorKind::Algorithm));
        assert_eq!(summary.target, None);
        assert!(!format!("{summary:?}").contains(SECRET));
    }

    #[test]
    fn stream_error_summary_preserves_served_target_without_source_text() {
        let error = LlmClientError::Timeout {
            source: std::io::Error::other(SECRET).into(),
        };

        let summary = stream_error_summary(&error, Some(&ModelId::from("fallback")));

        assert!(matches!(summary.kind, RouteErrorKind::Timeout));
        assert!(matches!(summary.phase, RouteErrorPhase::DuringStream));
        assert_eq!(
            summary.target.as_ref().map(ModelId::as_str),
            Some("fallback")
        );
        assert!(!format!("{summary:?}").contains(SECRET));
    }

    #[test]
    fn stream_error_summary_uses_context_window_model_without_a_served_target() {
        let error = LlmClientError::ContextWindowExceeded {
            model: ModelId::from("weak"),
            message: SECRET.to_string(),
        };

        let summary = stream_error_summary(&error, None);

        assert!(matches!(
            summary.kind,
            RouteErrorKind::ContextWindowExceeded
        ));
        assert!(matches!(summary.phase, RouteErrorPhase::DuringStream));
        assert_eq!(summary.target.as_ref().map(ModelId::as_str), Some("weak"));
        assert!(!format!("{summary:?}").contains(SECRET));
    }

    #[test]
    fn client_error_kinds_have_stable_telemetry_values() {
        let cases = vec![
            (
                LlmClientError::ContextWindowExceeded {
                    model: ModelId::from("weak"),
                    message: SECRET.to_string(),
                },
                "context_window_exceeded",
            ),
            (
                LlmClientError::Transport {
                    source: std::io::Error::other(SECRET).into(),
                },
                "transport",
            ),
            (
                LlmClientError::InvalidResponse {
                    source: std::io::Error::other(SECRET).into(),
                },
                "invalid_response",
            ),
            (
                LlmClientError::RequestTranslation(SECRET.to_string()),
                "request_translation",
            ),
            (
                LlmClientError::RequestEncoding(SECRET.to_string()),
                "request_encoding",
            ),
            (
                LlmClientError::ResponseTranslation(SECRET.to_string()),
                "response_translation",
            ),
            (
                LlmClientError::Configuration {
                    message: SECRET.to_string(),
                },
                "configuration",
            ),
            (
                LlmClientError::InvalidRequest {
                    message: SECRET.to_string(),
                },
                "invalid_request",
            ),
            (LlmClientError::General(SECRET.to_string()), "other"),
        ];

        for (error, value) in cases {
            let summary = stream_error_summary(&error, None);
            assert_eq!(summary.kind.as_str(), value);
            assert!(!format!("{summary:?}").contains(SECRET));
        }
    }

    #[test]
    fn route_error_phases_have_stable_telemetry_values() {
        assert_eq!(RouteErrorPhase::BeforeResponse.as_str(), "before_response");
        assert_eq!(RouteErrorPhase::DuringStream.as_str(), "during_stream");
    }

    #[test]
    fn direct_client_errors_do_not_claim_a_target() {
        let error = RunnerError::Client(LlmClientError::Timeout {
            source: std::io::Error::other(SECRET).into(),
        });

        let summary = error.execution_error_summary();

        assert!(matches!(summary.kind, RouteErrorKind::Timeout));
        assert!(matches!(summary.phase, RouteErrorPhase::BeforeResponse));
        assert_eq!(summary.target, None);
        assert!(!format!("{summary:?}").contains(SECRET));
    }

    #[test]
    fn runner_request_and_configuration_errors_are_classified() {
        let configuration = RunnerError::configuration(SECRET);
        assert!(matches!(
            configuration.execution_error_summary().kind,
            RouteErrorKind::Configuration
        ));

        let unsupported = RunnerError::AuxiliaryUnsupported;
        assert!(matches!(
            unsupported.execution_error_summary().kind,
            RouteErrorKind::InvalidRequest
        ));
    }
}
