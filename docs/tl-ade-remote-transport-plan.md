# Zed Remote Transport for tl-ade

Status: M0-M4 implemented and validated; M5 optional

Date: 2026-09-09

M4 acceptance (2026-09-10): a live `sam-choi` sandbox passed URL activation,
remote server startup, remote file edit/save/reopen, terminal execution, remote
extension directory upload, language-server startup, reconnect, process cleanup
after Zed termination, loopback tunnel verification, credential non-disclosure,
and unchanged sandbox TTL across a long-lived connection. The client serializes
AgentENV process RPCs and retries one transient heartbeat failure; directory
uploads omit the file-only `--user` option.

Implementation note (2026-09-09): the operator selected a guest-side supervisor
instead of an upstream AgentENV change. The bundled supervisor runs as
`developer` and enforces a five-second lease renewed by local heartbeats. Live
tests on `sam-choi` passed binary streaming, exit status, SIGTERM/SIGKILL cleanup,
and tunnel-loss cleanup; healthy sessions survive repeated lease periods. The
local worker also detects death of its Go parent, preventing a surviving worker
from renewing an orphan. See the [implementation findings and limitations](../../tl-ade/docs/remote-transport-spike.md).

## Objective

Allow Zed to open and operate on a project inside an existing `tl-ade`
developer sandbox without requiring SSH. The first implementation should use
the local `tl-ade` executable as the security and lifecycle boundary, with
AgentENV connectivity remaining behind its existing loopback-only tunnel.

The target data path is:

```text
Zed
  -> local tl-ade child process
  -> loopback-managed AgentENV tunnel
  -> process inside the selected developer sandbox
```

Zed should communicate with the local helper over pipes. It should not open a
new externally reachable listener, receive an AgentENV API key, or connect to
the AgentENV runtime directly.

## Initial scope

The first version will:

- attach to one already-running `tl-ade` sandbox;
- require an explicit owner alias;
- start the Zed remote server inside that sandbox;
- support remote project files, terminals, LSP, and extensions;
- support reconnect and child-process cleanup;
- use a non-PTY stream for the remote-server RPC protocol;
- use the existing `tl-ade` managed loopback tunnel;
- use immutable/versioned Zed remote-server binaries through Zed's existing
  download and validation flow.

The first version will not:

- provision, delete, snapshot, or otherwise mutate sandbox lifecycle from Zed;
- expose a TCP proxy to Zed or to the network;
- accept an arbitrary sandbox ID from Zed settings;
- claim to provide multi-tenant authorization;
- implement remote port forwarding;
- use `tlab dev shell` as the transport.

## Security model

This feature is for a trusted local operator attaching Zed to that operator's
developer sandbox. It is not a new authorization boundary. The current
AgentENV compatibility key is shared, and `SANDBOX_OWNER` plus local inventory
are selectors rather than independent authorization claims.

The design must preserve these boundaries:

1. Zed receives only an owner alias and remote path. AgentENV credentials stay
   inside `tl-ade`'s credential/configuration handling.
2. `tl-ade` resolves the sandbox from the owner's trusted inventory and
   verifies the live owner, runtime, image, and sandbox state before starting a
   process.
3. The managed AgentENV tunnel remains bound to loopback.
4. The proxy process runs as the sandbox developer user. It must not use
   `sudo`, a privileged Kubernetes exec path, or a privileged runtime
   container.
5. The remote-server RPC stream uses pipes and no PTY. A PTY could translate
   bytes, merge streams, echo input, and corrupt the protocol.
6. Command, cwd, environment, owner, and path arguments are passed as argv or
   structured fields. Do not construct a shell command from untrusted Zed
   workspace data.
7. Diagnostics go to stderr. Binary stdout is reserved for the caller's
   protocol and must never be logged or decorated.
8. A disconnected local process must terminate its remote process, or the
   AgentENV process API must provide an equivalent bounded cleanup guarantee.
9. TTL renewal must be bounded and explicit. A long-lived Zed connection must
   not accidentally leave the sandbox at the short TTL used by interactive
   AgentENV connections, nor renew it forever after Zed exits.

Relevant existing behavior:

- `tl-ade sandbox shell` requires a TTY and uses `aenv connect`:
  `tl-ade/internal/app/commands.go` and `tl-ade/scripts/sandbox-shell.sh`.
- The managed AgentENV tunnel is intentionally loopback-only:
  `tl-ade/scripts/agentenv-tunnel.sh`.
- Mode `0600` protects against accidental reads but is not isolation from code
  running as the sandbox developer UID; the developer image also permits
  passwordless `sudo`:
  `tl-ade/docs/training-access.md`.

## Phase 0: validate the AgentENV stream primitive

This is the critical dependency. The current CLI modes do not provide the
required combination of bidirectional stdin, separate stdout/stderr, and no
PTY:

- `aenv connect` is interactive and PTY-oriented.
- `aenv exec` is non-interactive and currently does not provide streamed stdin.

Before implementing the Zed transport, validate that AgentENV can expose a
process operation with:

- streamed stdin;
- separate stdout and stderr;
- exit-code propagation;
- cancellation when the local stream closes;
- optional cwd and environment;
- binary-safe data.

Create a local smoke test with the intended contract:

```bash
tl-ade sandbox exec --name <owner> -- /bin/cat
```

It must round-trip arbitrary bytes exactly, preserve stderr separately, and
return the remote exit code.

If AgentENV v0.1.3 cannot expose this operation, add the smallest upstream
client/CLI capability needed, then pin the resulting version in
`tl-ade/images/developer-sandbox/versions.env`. Do not emulate the operation
with a PTY, shell echoing, or repeated one-shot `aenv exec` calls.

Phase 0 deliverables:

- confirmed AgentENV process API contract;
- decision to extend `aenv` or consume an existing client library;
- byte-stream, cancellation, and exit-code smoke tests;
- documented behavior when the sandbox or tunnel disappears.

## Phase 1: add a safe tl-ade process interface

Add a shared streamed-process implementation in `tl-ade`, exposed through
commands equivalent to:

```bash
tl-ade sandbox exec \
  --name <owner> \
  --cwd /home/developer/project \
  --env KEY=value \
  -- <program> <args...>
```

This command is for terminal and task processes. It should support an optional
TTY mode for interactive terminal use, but the default must be non-PTY and
binary-safe.

Add a constrained proxy entry point for Zed:

```bash
tl-ade sandbox proxy \
  --name <owner> \
  --binary /home/developer/.zed_server/zed-remote-server-... \
  --identifier <zed-identifier> \
  [--reconnect]
```

The proxy command should validate the owner and sandbox through existing
inventory/runtime checks, then `exec` the underlying AgentENV stream process.
It should not print startup banners or progress messages to stdout.

Add a file-transfer operation for Zed's remote-server and extension uploads:

```bash
tl-ade sandbox upload \
  --name <owner> \
  --source <local-path> \
  --destination <remote-path>
```

Prefer AgentENV's native upload capability. If ownership adjustment is needed,
perform it inside the guest as the expected developer user and return a clear
error on failure.

Implementation work in `tl-ade`:

- add command/options and application methods in `internal/cli` and
  `internal/app`;
- reuse `withTunnel` and `ensure_agentenv_health` rather than creating another
  tunnel manager;
- add one shared process/stream path rather than duplicating behavior between
  `exec` and `proxy`;
- preserve process exit codes and cancellation;
- keep control-plane credentials in the existing owner-only AgentENV client
  state;
- add tests for invalid owners, stale inventory, cross-owner IDs, binary
  streams, stderr separation, cancellation, and credential non-disclosure.

## Phase 2: implement the Zed transport

Zed already has the needed child-process RPC pump in
`crates/remote/src/transport.rs`, and Docker is the closest existing
non-SSH implementation in `crates/remote/src/transport/docker.rs`.

Add a `TlAdeRemoteConnection` with options containing only non-secret
connection identity/configuration, initially:

```rust
struct TlAdeConnectionOptions {
    owner: String,
    command: String,
}
```

The command should default to `tl-ade`; a later global setting can override
the executable path for GUI-launched Zed environments where `~/.local/bin` is
not inherited in `PATH`. The AgentENV API key must not be part of this type.

The transport constructor should use `tl-ade sandbox exec` for:

- Linux/platform and architecture detection;
- OS version detection;
- shell and home-directory detection;
- checking for the expected remote-server binary;
- creating the remote-server directory;
- downloading/extracting the binary in the guest when appropriate.

`start_proxy` should:

1. launch `tl-ade sandbox proxy` with stdin, stdout, and stderr piped;
2. pass the Zed identifier and reconnect flag as argv;
3. reuse `handle_rpc_messages_over_child_process_stdio`;
4. kill the local child on disconnect;
5. report non-zero remote exit status to the Zed connection state.

`build_command` should return a `CommandTemplate` that launches
`tl-ade sandbox exec`, passing cwd, environment, program, and arguments as
structured/quoted arguments. It should request a PTY only for interactive
terminal commands.

`upload_directory` should use `tl-ade sandbox upload` from a background task.

`build_forward_ports_command` should return an explicit unsupported error in
the first version. A later implementation can use an AgentENV guest-network
forwarding primitive if one becomes available.

Likely Zed files:

- `crates/remote/src/remote_client.rs`;
- `crates/remote/src/transport.rs`;
- new `crates/remote/src/transport/tl_ade.rs`;
- `crates/remote/src/remote.rs`;
- `crates/remote/src/remote_identity.rs`;
- `crates/workspace/src/persistence/model.rs`;
- `crates/workspace/src/persistence.rs`;
- `crates/recent_projects/src/remote_connections.rs`;
- remote connection/title-bar icon and display-name match arms.

Add unit tests for option identity, persistence round-tripping, command
construction with spaces/quotes, non-PTY proxy startup, reconnect, and
unsupported port forwarding.

## Phase 3: minimal activation and persistence

For the first end-to-end prototype, use a URL so the UI does not block the
transport work:

```text
tl-ade://<owner>/~/code/<project>
```

Interpretation:

- URL authority: the `tl-ade` owner alias;
- URL path: the remote guest path;
- `~/...`: the sandbox developer home, expected to resolve to
  `/home/developer/...`.

Add parsing in Zed's open-listener path and construct
`RemoteConnectionOptions::TlAde`.

Then add persistence support:

- `RemoteConnectionKind::TlAde`;
- `RemoteConnectionIdentity::TlAde` keyed by owner;
- workspace database serialization/deserialization;
- recent-project matching by owner and remote path;
- title-bar display such as `tl-ade / <owner>`;
- a dedicated icon and connection status text.

Do not persist credentials. If the executable path becomes configurable, store
it as explicit local configuration rather than deriving it from workspace
contents.

## Phase 4: end-to-end acceptance

Using an existing human `tl-ade` sandbox:

1. Open a remote path from the `tl-ade://` URL.
2. Verify the remote server starts and becomes ready.
3. Open, edit, save, and reopen files.
4. Start a remote terminal and run a command.
5. Verify LSP startup and extension installation.
6. Disconnect and reconnect.
7. Kill Zed during a proxy session and verify remote-process cleanup.
8. Confirm the AgentENV tunnel remains loopback-only.
9. Confirm API keys are absent from process arguments, Zed settings, and logs.
10. Verify sandbox TTL behavior before and after a long-lived connection.

Suggested checks:

```bash
cd ~/repos/tl-ade
go test ./...

cd ~/repos/zed
cargo test -p remote
cargo test -p workspace
cargo test -p remote_connection
cargo test -p recent_projects
./script/clippy
```

## Phase 5: tlab CPU pods

Treat `tlab` as a later backend sharing the Zed local-process transport shape.
Use `tlab dev run`, not `tlab dev shell`: `dev run` already streams
stdin/stdout/stderr through non-TTY `kubectl exec` and preserves the remote
exit code.

The eventual launcher would require explicit non-interactive selection:

```bash
tlab dev run \
  --team <team> \
  --profile cpu \
  --name <pod-name> \
  -C /home/<user>/<project> \
  -- <program> <args...>
```

`--profile cpu` and `--name` are important because `tlab dev run` refuses to
open an interactive picker when stdin is piped. Pod provisioning remains a
separate `tlab dev up` workflow.

Once the tl-ade transport is stable, the process-launching portion can be
generalized so Zed has one local-command transport with two launchers:

```text
tl-ade sandbox proxy
tlab dev run --profile cpu --name ...
```

Do not generalize this before the AgentENV stream contract and tl-ade cleanup
semantics are proven.

## Milestones and sequencing

1. **M0 — AgentENV spike:** prove non-PTY bidirectional streaming and cleanup.
2. **M1 — tl-ade process API:** ship `sandbox exec`, `sandbox proxy`, and
   upload behavior with security tests.
3. **M2 — Zed transport:** connect, bootstrap the remote server, and open a
   project through a manually constructed connection option.
4. **M3 — activation:** add `tl-ade://` parsing, persistence, and basic UI
   presentation.
5. **M4 — hardening:** reconnect, TTL, cleanup, logging, and integration tests.
6. **M5 — optional tlab backend:** reuse the proven local-process transport
   for CPU development pods.

The project should stop after M0 if AgentENV cannot provide a secure,
non-PTY, bidirectional process stream without an acceptable upstream change.
