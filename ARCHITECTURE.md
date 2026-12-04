# OneCX Pipecat: Architecture Overview

## Purpose

OneCX Pipecat is the foundation for **authenticated voice sessions** in OneCX.
It is a Python FastAPI service that exposes a single WebSocket voice endpoint.
Every external dependency (authentication, chat, agent configuration,
permissions, MCP tools, speech, persistence) sits behind a replaceable adapter,
so the service can run, be tested and be linted without cloud credentials.

> **Status:** each voice session runs one long-lived Pipecat pipeline
> (`FastAPIWebsocketTransport` → STT → LLM → TTS) driven by the agent's pinned
> configuration. Speech defaults to deterministic in-memory services until the
> AWS provider is selected; the LLM comes from the agent's provider.

## How Pipecat works (background)

[Pipecat](https://pipecat.ai) is an open-source Python framework for real-time
voice and multimodal agents.

| Concept | Description |
|---|---|
| **Frames** | Typed units of data flowing through the system: audio, transcriptions, LLM text, synthesized audio, and control signals (start, end, interrupt). |
| **Frame processors** | Single-purpose stages that consume frames and emit frames. |
| **Pipeline** | An ordered chain of processors, typically `transport in → STT → context aggregation → LLM → TTS → transport out`. |
| **Transport** | The real-time carrier: WebRTC, WebSocket or telephony. |
| **Services** | Pluggable STT, LLM and TTS vendors. The LLM can call tools, including MCP tools. |
| **Worker and runner** | `PipelineWorker` runs the pipeline; `WorkerRunner` manages its lifecycle. Interruptions (barge-in) are handled by the pipeline. |

OneCX Pipecat wraps this model with OneCX authentication, permissions, agent
configuration and tool policy.

## Component overview

Diagram: [component-overview.drawio](docs/diagrams/component-overview.drawio)

| Component | Responsibility |
|---|---|
| **Entrypoint** | Builds the container and the application, and starts uvicorn. |
| **HTTP / WebSocket app** | A health endpoint (status, Pipecat version, adapter and speech provider names) and the voice WebSocket. It rejects query parameters, runs the JSON handshake until a valid `start_session`, runs the expiry watcher, then hands the socket to the session's pipeline. |
| **Composition root (container)** | Owns one instance of each adapter and the credential resolver for the application's lifetime. |
| **Configuration** | Typed settings loaded from environment variables (prefix `ONECX_`, nested delimiter `__`), one group per adapter. |
| **Protocol** | The wire vocabulary: handshake and control commands, and typed events. |
| **Voice session** | Authenticates, pins the agent, enforces the MCP tool policy and runs the pipeline as one *run* per connection, with fresh LLM, STT and TTS each time. It outlives a disconnect, resumes with replay from durable entries, and restarts a run whose STT gave up. It contains no per-turn logic. |
| **Session registry** | Process-local map of live sessions, so a reconnect can resume within the grace period. |
| **Entry writer** | Session-scoped, ordered, coalescing and retried writes of Conversation Entries, with the ledger of open checkpoints that reconciliation interrupts. |
| **Pipeline package** | `builder` (assembly), `serializer` (wire ⇄ frames), `processors` (session control, wire events), `persistence` (aggregator hooks), `tools` (MCP and skill functions), `prompt`, `runner`. |
| **Services package** | `llm` (OpenAI, Ollama, Anthropic from the pinned provider/model), `speech` (AWS Transcribe/Polly or in-memory), `credentials` (`credentialRef` → secret), `inmemory`. |
| **Domain models** | Principal, pinned agent configuration (provider, model, skills, MCP servers and tool rules), permission actions, conversation entries, tool proposals. |
| **Adapters** | Interfaces with implementations for each OneCX boundary (see below). |

### Pipeline

```
transport.input → session control → persistence gate → STT → transcript events
  → user aggregator → LLM → TTS → reply binding → wire events → transport.output
  → assistant aggregator
```

Turns are detected on the server by default (`speech.turn_detection=vad`): a
Silero VAD in the user aggregator starts the user turn on speech, which
interrupts the bot, and ends it after a pause once a transcript arrived. The
client then only streams audio. With `turn_detection=client` the client
delimits turns (`user_started_speaking` / `user_stopped_speaking`, push-to-talk)
through Pipecat's external user turn strategies. Either way the server reports
`user_started_speaking` / `user_stopped_speaking`. Persistence hangs on the
aggregators' turn events and on the captions delivered to the client: each
delivered caption extends the reply's hidden `IN_PROGRESS` checkpoint, which is
terminalized as `COMPLETED` or `INTERRUPTED`; `turn_complete` is sent only after
the terminal entry was stored. Service `ErrorFrame`s become non-fatal
`stt_failed` / `llm_failed` / `tts_failed` events. See the voice session
documentation for the full protocol and the recovery semantics.

### Adapters

| Adapter | Implementation | Backing service and behaviour |
|---|---|---|
| **Authentication** | JWT verification | Verifies the user's `apm-principal-token` (signature, issuer, expiry) against the Keycloak JWKS and yields a principal. Can read expiry without enforcing it. |
| **Service authentication** | OIDC client credentials | Pipecat's own token for outbound OneCX calls, in the way a BFF does it. |
| **Agent configuration** | HTTP | Fetches the agent configuration from the AI provider service. Missing, invalid, unreachable or voice-disabled agents fail the session start. |
| **Chat** | HTTP | Loads a chat by id as the user and confirms the user is a member. |
| **Permission** | HTTP | Checks the user's existing OneCX voice permission. Any error counts as "no permission". |
| **MCP** | Streamable-HTTP MCP client | Discovers tools per server and invokes tools. Redirects are never followed, so user tokens cannot leak to another host. |
| **Tool policy** | Pure functions | Resolves each tool to a permission from its server's tool rules, else the server's default for unlisted tools. |
| **Persistence** | `HttpChatPersistence` (default), `InMemoryPersistence` | Keyed by chat id: writes HUMAN/ASSISTANT Conversation Entries to onecx-chat-svc (`PUT /internal/chats/{id}/conversation-entries`, idempotent by key; chat-svc copies terminal entries into the messages), replays them in sequence order on resume, lists open checkpoints for reconciliation, and loads the chat history at start (`GET .../messages`). `ONECX_PERSISTENCE__BACKEND=inmemory` for tests and local runs. |

Speech and the LLM are Pipecat services built per session, not adapters.

The OneCX boundaries (authentication, agent configuration, chat, permission,
MCP) always use their real implementation. There is no in-memory fallback that
a deployment could silently run on. Only speech (by default), the opt-in
`inmemory` persistence backend and the test-only LLM override are in-memory.

## Session protocol

Handshake: `start_session` → `session_ready` (+ `degraded_capability`), or
`resume_session` → `session_ready{resumed}` after a disconnect (protocol
version 5). After that the pipeline's serializer carries:

| Client → server | Server → client |
|---|---|
| `audio` (base64 PCM16); with client turn detection also `user_started_speaking`, `user_stopped_speaking` | `transcript`, `user_started_speaking`, `user_stopped_speaking`, `assistant_text`, `assistant_audio`, `bot_started_speaking`, `bot_stopped_speaking`, `interrupted`, `turn_complete` |
| `refresh_token`, `stop` | `error` (typed code, `retryable`), `degraded_capability`, `capability_restored`, `session_closed` (reason) |

Error codes: `authentication_failed`, `chat_not_accessible`,
`voice_not_permitted`, `config_unavailable`, `unsupported_language`,
`token_expired`, `session_max_duration`, `session_idle_timeout`,
`audio_message_too_large`, `illegal_state`, `principal_mismatch`, `bad_command`,
`stt_failed`, `llm_failed`, `tts_failed`, `persistence_failed`, `session_not_found`.

`session_closed.reason` is a closed set of typed outcomes (`client_stopped`,
`token_expired`, `context_inconsistent`, `persistence_inconsistent`, `start_failed`, `pipeline_ended`,
`session_max_duration`, `session_idle_timeout`, `audio_message_too_large`).
The last three are the session limits: the maximum duration is checked by the
watcher, the idle timeout by Pipecat's idle detector (`on_idle_timeout`, with
client turns counted as activity) and the audio size by the serializer, which
flags an oversized message so that `SessionControl` ends the session. Each
sends `error{code}`, `session_closed{reason}` and closes with 1000 (1008 for
the audio size).
## Session lifecycle

### States

```
CREATED ──start ok──▶ READY ──stop / token expired / limit──────────▶ CLOSED
   │                   │  ▲                                           ▲
   │          disconnect  resume (same user, within grace)           │
   │                   ▼  │                                           │
   │                 DETACHED ──grace period / token expiry / max duration
   └────start fails (fail closed)─────────────────────────────────────▶ CLOSED
```

### Connection handling

1. The connection is rejected if it carries any query parameter. Tokens must
   never be in the URL.
2. The socket is accepted unauthenticated and a new session is created.
   Authentication is established by the first message.
3. A background watcher checks token expiry periodically, so an idle session
   still ends when its token expires: it sends `token_expired` and
   `session_closed`, stops the pipeline and closes with 1008. The same tick
   ends a session that reached its maximum duration (`session_max_duration`, 1000).
4. Until a valid `start_session` arrives, a malformed or unknown message
   produces a `bad_command` error. Afterwards the pipeline owns the socket.
5. A client disconnect ends the run: the reply in flight is interrupted, queued
   writes drain, open checkpoints are interrupted, and the session waits
   `DETACHED` for a `resume_session` within `voice.resume_grace_secs`. The
   session ends for good on `stop`, on token expiry, on a session limit, on a
   failed start, on a non-retryable persistence failure, or when the grace
   period passes. The session-scoped watcher keeps checking expiry and the
   maximum duration while it is detached.

### Starting a session

Every step fails closed with a typed error, followed by `session_closed`.

1. **Authenticate** the token carried in the message.
2. **Load the chat** as the user and require that the user belongs to it.
3. **Check the voice permission.**
4. **Pin the agent configuration** for the whole session (provider, model,
   system prompt, skills, MCP servers). Configuration changes apply to the next
   session.
5. **Build the LLM and speech services.** Unusable provider, model or
   credential fails with `config_unavailable`; an unsupported language with
   `unsupported_language`.
6. **Discover MCP tools once** on the agent's own servers, forwarding the
   user's tokens.
7. **Filter the tools**: only tools resolved to `ALWAYS_ALLOW` are advertised
   (as Pipecat functions, plus `activate_skill` when skills exist).
   `ALWAYS_ASK` and `DENY` tools are withheld.
8. **Become ready**: emit `session_ready`, plus one `degraded_capability` per
   MCP server that failed. The session continues without that server's tools.

### While the session is ready

- **Expiry guard:** the watcher ends sessions with expired tokens.
- **Session limits:** maximum duration, idle timeout and maximum audio message
  size each end the session with a typed outcome (see the session protocol).
- **Voice turn:** handled entirely by the pipeline (see above). Empty or
  noise-only input stays ephemeral. A turn persists one human entry and, if a
  complete caption reached the client, one assistant entry, checkpointed while it
  streams and terminalized as `COMPLETED` or `INTERRUPTED`, and then emits
  `turn_complete`.
- **Partial failure:** a failed utterance (`stt_failed`, retryable) leaves no
  entry; an STT service that gave up is replaced by restarting the run. A failed
  MCP call gives the model one structured "unavailable" result and the client
  one `degraded_capability`. A failed entry write blocks new turns until its
  retry succeeded (`capability_restored`); a rejected write closes the session.
- **Token refresh:** the new token is verified and must belong to the same
  subject and tenant. A refresh can extend a session but never switch its user,
  because chat access and voice permission are only checked at start.
- **Tool invocation:** LLM function calls reach `VoiceSession.invoke_tool`; only
  tools in the session's allowed list can run, on servers from the pinned
  configuration, with the user's tokens forwarded.
- **Stop:** ends the session and returns the user to typed chat.

### Sequence

Diagram: [session-sequence.drawio](docs/diagrams/session-sequence.drawio)

## Security properties

- Tokens travel only in the first message, never in the URL.
- Every start step fails closed with a typed error.
- The agent configuration and the tool allow-list are fixed at session start.
- Pipecat's own service token is never sent to per-agent MCP servers. Only the
  user's tokens are.
- MCP calls never follow redirects.
- Token refresh cannot change the session's user.
- A resume re-verifies the tokens, chat access and voice permission and must belong to
  the session's user; a session has one connection at a time.
- Tokens expire mid-session even when the client is idle.

## Quality and delivery

- **Tests:** async-first `pytest` suite covering the models, configuration,
  adapters, container, factory, session, application and WebSocket behaviour,
  using shared fakes for the external services.
- **Linting:** `ruff`, enforced by a pre-commit hook and CI.
- **CI:** tests, lint and documentation build on Python 3.11 and 3.12, without
  credentials.
- **Documentation:** an Antora module covering local setup, the configuration
  reference, adapter interfaces and the voice session.

## Known gaps and next steps

- Chat history carries only user/assistant text: the typed-history `Message`
  that chat-svc creates for an INTERRUPTED entry has no status marker, and tool
  entries are not persisted. The history is loaded once at start, so messages
  typed into the chat during a voice session are not seen by it.
- A resumed run replays only Conversation Entries. Typed chat is not stored as
  Conversation Entries yet, so typed history from before the session is missing
  from a resumed context.
- chat-ui does not reconnect yet (`resume_session`, onecx/internal-tasks#843);
  today a dropped connection ends the voice session for the user.
- The session registry is in process memory: a resume must reach the same pod
  (one replica or session affinity), and a pod restart ends its sessions. Their
  open checkpoints are interrupted only once they are older than the maximum
  session duration plus the grace period.
- Server VAD relies on the browser's echo cancellation; without it the bot's
  own voice can open a user turn and interrupt itself. A minimum-words start
  strategy would harden this.
- Support `ALWAYS_ASK` tool proposals and decisions. The models exist, but the
  flow does not.
- OAuth provider authentication for the LLM (only API-key credentials work).
- Add a WebRTC carrier.
