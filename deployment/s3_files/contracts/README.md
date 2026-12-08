[← BADGERS home](../../../README.md)

# BADGERS integration contracts

These versioned JSON Schema documents define the shared non-UI integration
boundary. They are staged into every configuration release under `contracts/`.
Their configuration-release version is independent of the Git source release;
see the repository [Release Guide](../../../RELEASE_GUIDE.md).

| Contract | Purpose |
| --- | --- |
| `badgers-agent-request-v1.json` | Headless Agent API request |
| `badgers-operation-result-v1.json` | Terminal pointer manifest returned by Headless and future Gateway tools |
| `badgers-operation-record-v1.json` | Durable operation-index record |
| `badgers-operation-plan-v1.json` | Deterministic, private workflow plan |
| `badgers-document-understanding-request-v1.json` | No-question Headless request for the selected `document-understanding` profile |
| `badgers-details-delegation-request-v1.json` | Bounded supervisor request to the existing BADGERS details runtime |
| `badgers-details-delegation-result-v1.json` | Non-canonical details-runtime findings returned to the supervisor |
| `badgers-document-supervisor-request-v1.json` | Bounded native/sentinel evidence supplied to the internal Headless supervisor |
| `badgers-document-supervisor-result-v1.json` | Normalized, noncanonical supervisor decisions from which the runner derives bounded details delegations |
| `badgers-native-page-evidence-v1.json` | Native DOCX/PPTX adapter's bounded page/slide-evidence index; it points to, but does not replace, canonical native XML when a valid spine exists |
| `badgers-workflow-definition-v1.json` | Approved declarative workflow definition |
| `badgers-routing-policy-v1.json` | Classifier-led routing policy |
| `badgers-gateway-mcp-v1.json` | Future Gateway workflow-tool catalog |

The result contract contains S3 references and bounded summary metadata only.
Specialist, classification, correlation, and report artifacts remain in their
native formats in the private output bucket.

`badgers-agent-request/v1` requires a private `s3://` document URI, a session
ID, and an instruction. It accepts only `auto` and `manual` routing modes. It
does not accept output prefixes, role ARNs, Lambda ARNs, or arbitrary
configuration URIs.

For `manual` requests, `requested_capabilities` may contain only approved
capability tags, never specialist or Lambda identifiers. A resolved plan must
include every workflow invariant. The authoritative catalog is staged from
`workflows/`, `routing_policies/`, and `workflow_metadata/` into each
agent-runtime or workflow-runner profile's immutable release.

The implemented entry point in this candidate is the authenticated Headless
Agent API. `badgers-gateway-mcp-v1.json` is a forward contract only: no
customer-facing BADGERS Gateway MCP endpoint or raw specialist MCP tools are
published yet.

The implemented Headless `document-understanding` workflow enforces these
contracts through the private Step Functions runner. It records a
`visual_sentinel` rubric, invokes the no-tool supervisor with only bounded
private evidence references, and accepts a details delegation only when the
supervisor returns a normalized request. The runner enforces tenant ownership,
the selected release, page/image scope, deadline, optional image enhancement,
and the maximum five permitted analysis capabilities before invoking the
details runtime. Supervisor, details, OCR, and sentinel outputs are
noncanonical supporting evidence; the PDF/image correlation spine or valid
native DOCX/PPTX spine remains canonical.
