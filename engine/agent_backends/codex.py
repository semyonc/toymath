#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""codex.py - the experimental personal-Codex backend.

Opt-in and local: the user signs into their own Codex account, and the run
consumes their own entitlement. ToyMath never handles a raw ChatGPT token,
never proxies model traffic, and never shares an account.

The trust boundary is unchanged. Codex chooses strategy and calls tools; the
tactic registry, the independent numeric oracle, and the ledger remain the
only authority for a mechanically checked result. Codex prose is narrative
and can never become a designated value.

Capability containment is the part that needs saying out loud. Codex is
normally a coding agent, so the thread is created with an empty working
directory outside the repository, a read-only sandbox, no network, and every
available capability switch off. The pinned 0.177.3 runtime still leaves
one native tool visible - `request_user_input`, inside a `message_user`
namespace - and offers no endpoint that reports the effective tool list.
ToyMath accepts that residual exposure for this experimental backend under
four independent controls: the generated role policy, the isolated runtime,
an exact model-visible tool-set contract test, and this client, which
refuses every tool call outside the canonical surface and invalidates any
run that reaches for a native one.

The exception was re-reviewed when the pin moved from 0.144.4 (2026-12-12),
because the contract test failed as designed: that runtime left three
residuals (`update_plan`, `request_user_input`, `view_image`), and 0.177.3
with the same switches leaves a different three (`message_user`,
`view_image`, and a new `goals` namespace of three tools). Measured against
the real binary, `features.goals=false` removes the goal tools and
`features.view_image=false` now removes `view_image` (on 0.144.4 no switch
did), so the accepted residual set SHRANK from three names to one.

The same review looked at what the runtime does WITHOUT a model-visible
tool, which the tool-set contract cannot see. Three things, each with a
switch now pinned (see CONTAINMENT_OVERRIDES): it starts the user's login
shell, sourcing their rc files, to snapshot it into the home; it installs
bundled skills into the home and lists them in the developer message; and
0.177.3's app-server runs with analytics ON. The first two were already
true of 0.144.4.
"""
import json
import logging
import os
import re
import threading
import tomllib

from agent_backends.base import (CAPABILITY, CAPABILITY_VIOLATION, COMPLETED,
                                 FAILED, INTERRUPTED, USER, AgentOutcome,
                                 DoAgentError, ThreadedRunHandle,
                                 ToolArgumentError, UnknownToolError)
from agent_backends import codex_transport
from agent_backends.codex_transport import (AppServerTransport, CodexError,
                                            CodexUnavailable)

log = logging.getLogger('toymath.agent.codex')

# The native tools the pinned runtime leaves visible with a clean dedicated
# home. Visible, and behaviourally prohibited: a run that invokes one is
# interrupted and produces no result. Anything beyond this set fails closed
# rather than being quietly accepted.
#
# The runtime now groups native tools into NAMESPACES, and a namespace is a
# container the model can call into, so the contract is over qualified
# member names (`model_tool_names`): a second tool appearing inside
# `message_user` must fail the contract exactly like a new top-level tool.
RESIDUAL_NATIVE_TOOLS = ('message_user.request_user_input',)

# the exact SDK/runtime pair the containment contract was validated against
PINNED_SDK_VERSION = '0.177.3'

#: ToyMath is installed from a clone, not PyPI, so the extra is named
#: against the project directory - `toymath[codex]` would not resolve.
INSTALL_HINT = 'uv pip install ".[codex]" from the ToyMath checkout'
HOME_VAR = 'TOYMATH_CODEX_HOME'
MODEL_VAR = 'TOYMATH_CODEX_MODEL'
#: the reasoning effort of a run (`low`, `medium`, ...): one of the values
#: the chosen model advertises. Unset, the model's own default applies.
EFFORT_VAR = 'TOYMATH_CODEX_EFFORT'
POLICY_FILE = 'AGENTS.md'
POLICY_HEADER = '# ToyMath Codex role'
CONFIG_FILE = 'config.toml'
WORKDIR = 'workdir'

#: Marks a directory as ToyMath's own Codex home. `ensure_home` overwrites
#: the policy file, so it must be able to tell its home from a directory
#: that merely got named in TOYMATH_CODEX_HOME by mistake.
OWNER_MARKER = '.toymath-codex-home'
OWNER_NOTE = ('This directory is the ToyMath Codex home. It is created and\n'
              'rewritten by ToyMath; do not keep anything of your own here.\n')

#: TOML bare keys, the only server names a dotted `--config` override can
#: address unambiguously
_BARE_KEY = re.compile(r'^[A-Za-z0-9_-]+$')

#: An interrupted login cleans up on the Stop path, where the transport's
#: ordinary request timeout would hold the kernel far too long.
LOGIN_CANCEL_TIMEOUT = 5.0

# Every capability switch the pinned runtime offers, off. The one residual
# survives this list - that is the documented, accepted exception - but
# shell, patch, web, apps, plugins, and subagents do not.
#
# Every entry must be a key the runtime RECOGNISES. It reports an unknown or
# renamed one as "... is ignored" and carries on, so a key that stopped
# meaning anything contains nothing while still looking like containment:
# `tools.view_image=false` sat here through 0.144.4 and is reported ignored
# by 0.177.3. The contract test fails on any such warning.
#
# MCP is deliberately NOT here: it has no global switch in this runtime.
# Measured against the real binary, `mcp_servers={}` does not clear an
# inherited table (overrides merge into the config rather than replacing it),
# and only `mcp_servers.<name>.enabled=false` works - so MCP is contained by
# `mcp_overrides()`, per server, by name.
CONTAINMENT_OVERRIDES = (
    'approval_policy="never"',
    'sandbox_mode="read-only"',
    'web_search="disabled"',
    'tools.web_search=false',
    # Measured against the real 0.177.3 binary: this feature flag removes
    # `view_image`. The `tools.view_image=false` that used to stand here
    # never did, and 0.177.3 reports it as an ignored setting.
    'features.view_image=false',
    # A namespace of three tools (create_goal, get_goal, update_goal) that
    # 0.177.3 offers by default. A goal is state that outlives the turn and
    # a budget the model sets for itself; a ToyMath thread has neither.
    'features.goals=false',
    # No model-visible tool, so the tool-set contract cannot see it: at
    # thread start the runtime runs the user's login shell (`zsh -lc`,
    # sourcing their rc file and whatever that starts) to snapshot it into
    # the home - an environment that can hold exported secrets. Measured on
    # 0.144.4 and 0.177.3; with this switch no process is started.
    'features.shell_snapshot=false',
    # Bundled skills (image generation, OpenAI docs, a skill installer that
    # fetches from GitHub) are written into the home and listed in the
    # developer message, steering toward capabilities this thread does not
    # have. `bundled` stops the install; `include_instructions` stops the
    # listing, including skills an older runtime already installed here.
    'skills.bundled.enabled=false',
    'skills.include_instructions=false',
    'apps._default.enabled=false',
    'features.shell_tool=false',
    'features.unified_exec=false',
    'features.apps=false',
    'features.multi_agent=false',
    'features.hooks=false',
    'features.plugins=false',
    'features.remote_plugin=false',
    'features.image_generation=false',
    'features.in_app_browser=false',
    'features.computer_use=false',
    'features.browser_use=false',
    'features.workspace_dependencies=false',
    'features.skill_mcp_dependency_install=false',
    'features.tool_suggest=false',
    # The runtime has its own OpenTelemetry pipeline, and it is three
    # separate exporters (each `none | statsig | otlp-http | otlp-grpc`),
    # not one. A ToyMath thread ships nothing anywhere unless that is an
    # explicit, separate decision, so the two that can carry a payload off
    # this machine on their own are pinned:
    #   `exporter`         - logs; defaults to none
    #   `metrics_exporter` - defaults to STATSIG, which resolves in a
    #                        release build to a baked-in OTLP endpoint at
    #                        ab.chatgpt.com with a baked-in API key (both
    #                        still in the 0.177.3 binary). Under 0.144.4
    #                        `app-server` passed
    #                        default_analytics_enabled=false, which gated
    #                        it off; 0.177.3 does not - every turn's
    #                        metadata reports `analytics_enabled: true` -
    #                        so the gate that used to be a second lock is
    #                        open, and this pin holds on its own.
    'otel.exporter="none"',
    'otel.metrics_exporter="none"',
    # The gate itself, now ToyMath's decision rather than the binary's
    # default. The binary carries an analytics-events client for the
    # ChatGPT backend; a signed-out offline run sent it nothing, so its
    # traffic on a signed-in account was not observed, and the pin rests
    # on the flag. Measured on 0.177.3: with this pin the turn metadata
    # reports `analytics_enabled: false`, and the runtime's trace export
    # to a configured collector is unaffected.
    'analytics.enabled=false',
    # LANDMINE: `otel.trace_exporter` deliberately does NOT belong here,
    # tidy as the third line would look. It already defaults to none, so
    # pinning it buys no containment - and a `--config` override is
    # SessionFlags, which outranks `$CODEX_HOME/config.toml`. Measured:
    # adding it exports zero spans and says nothing at all, so it would
    # silently disable a trace exporter configured in this home's own
    # config.toml - the one door left open on purpose, because that is how
    # such an exporter's credential stays out of argv and off the process
    # table. Same trap for `otel.log_user_prompt`.
)

_runtime_lock = threading.RLock()
_runtime = {'transport': None}


# ---------------------------------------------------------------------------
# availability
# ---------------------------------------------------------------------------

def runtime_binary():
    """The Codex binary pinned by the optional extra.

    Deliberately never the `codex` on PATH: the contract is with the
    runtime the extra pins and the containment tests were run against, not
    with whatever version the user's CLI happens to be.
    """
    try:
        import codex_cli_bin
    except ImportError:
        return None
    try:
        return str(codex_cli_bin.bundled_codex_path())
    except Exception:
        return None


def available():
    return runtime_binary() is not None


def require_available():
    if not available():
        raise DoAgentError(
            'the experimental Codex backend needs its optional extra: '
            + INSTALL_HINT)


# ---------------------------------------------------------------------------
# the dedicated ToyMath Codex home
# ---------------------------------------------------------------------------

def home_path():
    """Where ToyMath keeps its own Codex home.

    Never `~/.codex`: the general CLI/desktop home carries MCP servers,
    plugins, apps, and project instructions that would leak capabilities
    into a math agent. ToyMath creates its own, and never reads or copies
    the other one - including its `auth.json`. `TOYMATH_CODEX_HOME` may
    move it, but not onto the general home.
    """
    configured = os.environ.get(HOME_VAR)
    if not configured:
        return os.path.join(os.path.expanduser('~'), '.toymath', 'codex-home')
    home = os.path.abspath(os.path.expanduser(configured))
    if _same_path(home, general_home_path()):
        raise DoAgentError(
            f'{HOME_VAR} points at the general Codex home ({home}). ToyMath '
            'keeps a separate one so it neither inherits that home\'s '
            'capabilities nor overwrites its configuration - choose another '
            'directory.')
    return home


def general_home_path():
    """The Codex CLI/desktop home ToyMath must stay out of."""
    configured = os.environ.get('CODEX_HOME')
    if configured:
        return os.path.abspath(os.path.expanduser(configured))
    return os.path.join(os.path.expanduser('~'), '.codex')


def _same_path(left, right):
    try:
        return os.path.realpath(left) == os.path.realpath(right)
    except OSError:                                # pragma: no cover
        return os.path.normcase(left) == os.path.normcase(right)


def role_policy(tool_names=None):
    """The generated role policy, with or without the tool allowlist.

    Both forms reach the model on every run: the durable one from the
    dedicated home's global `AGENTS.md`, the per-thread one as
    `developerInstructions`. So only the per-thread form may enumerate.

    LANDMINE: the allowlist depends on the *session* - `plot` and `tikz`
    exist only when the figure sandboxes resolved - while the home file is
    written once, by whichever command happens to start the kernel's
    runtime. Baking names into it produced a global instruction listing
    seven tools while the thread offered nine, and a model that read both
    obeyed the stricter one: it refused to draw a diagram it had a working
    `tikz` tool for. The durable form therefore states the role and the
    prohibitions - which never vary - and defers the list to the thread.

    This is guidance to a model, not a security boundary. The boundaries
    are the isolated runtime, the exact tool-set contract, and a client
    that refuses anything outside the surface.
    """
    if tool_names is None:
        allowed = 'the ToyMath dynamic tools supplied with each thread'
    elif not tuple(tool_names):
        # A harness stage (context preparation) runs on a thread with no
        # tools at all. Saying "use only: " with an empty list reads as a
        # truncated sentence; say what is true instead.
        allowed = 'no tools - this thread supplies none, so answer directly'
    else:
        allowed = ('the client-provided ToyMath dynamic tools: '
                   + ', '.join(tool_names))
    forbidden = ', '.join(RESIDUAL_NATIVE_TOOLS)
    return f"""# ToyMath Codex role

You are the reasoning component of the ToyMath symbolic mathematics system.
Use only {allowed}.
Never call any other tool, including {forbidden}, shell, filesystem, web,
MCP, app, connector, or subagent tools.

Which ToyMath tools exist is decided per thread and stated there; treat that
list as authoritative. If it cannot perform an action, report the
limitation; do not try an alternative capability. Only mechanically checked
ToyMath tool results may be presented as derived mathematics. Model prose is
explanatory and is not verified.

Figures reach the user's notebook directly; nothing comes back to you.
Attaching a tool result to the conversation (image, generatedImage) does
not show one - the provider refuses the whole turn.
"""


def ensure_home(home=None):
    """Create the dedicated home, its empty working directory, and the
    generated policy. Returns (home, cwd).

    Refuses to adopt a directory ToyMath did not create: `ensure_home`
    overwrites `AGENTS.md`, and a misdirected `TOYMATH_CODEX_HOME` must not
    silently rewrite somebody else's instructions.
    """
    home = home or home_path()
    _claim_home(home)
    workdir = os.path.join(home, WORKDIR)
    os.makedirs(home, mode=0o700, exist_ok=True)
    os.makedirs(workdir, mode=0o700, exist_ok=True)
    _write_if_changed(os.path.join(home, OWNER_MARKER), OWNER_NOTE)
    # the durable form: no allowlist, because this file outlives the session
    # that would define one (see role_policy)
    _write_if_changed(os.path.join(home, POLICY_FILE), role_policy())
    return home, workdir


def _write_if_changed(path, text):
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            if handle.read() == text:
                return
    except OSError:
        pass
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)


def _claim_home(home):
    """Raise unless `home` is ToyMath's to write into."""
    if not os.path.exists(home):
        return
    if not os.path.isdir(home):
        raise DoAgentError(f'the Codex home {home} is not a directory')
    if _adoptable(home):
        return
    raise DoAgentError(
        f'{home} already exists and was not created by ToyMath. The Codex '
        'backend keeps its own home - it rewrites AGENTS.md there and would '
        'inherit that directory\'s configuration - so point '
        f'{HOME_VAR} at a new directory instead.')


def _adoptable(home):
    try:
        entries = set(os.listdir(home))
    except OSError as exc:
        raise DoAgentError(f'the Codex home {home} is unreadable: {exc}')
    if not entries or OWNER_MARKER in entries:
        return True                    # empty, or already marked as ours
    # a home created before the marker existed: our own generated policy
    # next to the working directory we make
    if WORKDIR not in entries or POLICY_FILE not in entries:
        return False
    try:
        with open(os.path.join(home, POLICY_FILE), encoding='utf-8') as handle:
            return handle.read().startswith(POLICY_HEADER)
    except OSError:
        return False


def mcp_overrides(home):
    """Config overrides that disable every MCP server this home configures.

    The containment claim has to be enforced, not asserted. Measured against
    0.144.4 and again against 0.177.3, a home carrying one `mcp_servers`
    entry adds model-visible tools (`list_mcp_resources`,
    `list_mcp_resource_templates`, and `read_mcp_resource`, plus whatever
    the server itself lists), and a whole-table override does not remove
    them - only naming each server does. So they are enumerated here and
    switched off individually.

    A server whose name cannot be expressed as a dotted override key is a
    hard error: leaving one enabled is not an option.
    """
    names = _configured_mcp_servers(home)
    unsafe = [name for name in names if not _BARE_KEY.match(name)]
    if unsafe:
        raise DoAgentError(
            'the Codex home configures MCP servers ToyMath cannot reliably '
            'disable (' + ', '.join(repr(n) for n in unsafe) + '); remove '
            f'them from {os.path.join(home, CONFIG_FILE)}')
    return tuple(f'mcp_servers.{name}.enabled=false' for name in sorted(names))


#: The one region of the home's `config.toml` ToyMath owns. Everything
#: outside it survives a rewrite - the file is ToyMath's in practice, but
#: the runtime's own `config/value/write` RPCs and a human editor can both
#: reach it, so it is never clobbered wholesale.
TRACE_BLOCK_BEGIN = '# >>> toymath trace export >>>'
TRACE_BLOCK_END = '# <<< toymath trace export <<<'

TRACE_BLOCK_NOTE = (
    '# Written by ToyMath while TOYMATH_OBSERVABILITY is on, and removed\n'
    '# when it is off. Do not edit inside this block. It carries a\n'
    '# credential, which is why it lives here rather than in a --config\n'
    '# override: those become process arguments.')


#: Measured: once the runtime's trace exporter is on, EVERY span it raises
#: is exported. `trace_export_filter` accepts any span at any level, and
#: `RUST_LOG` reaches only its stderr layer - there is no verbosity knob.
#: An idle runtime raised 21 trace-level `auth` spans in 25s, each landing
#: in Langfuse as a separate trace. A parent-based sampler cuts that at the
#: root: a span exports only if it descends from a request ToyMath marked
#: sampled, so what ships is this run and nothing else (26 spans -> 4, zero
#: unrelated). Without it, an open kernel would bury the ledger's own
#: traces in `auth` noise.
TRACE_SAMPLER_ENV = {'OTEL_TRACES_SAMPLER': 'parentbased_always_off'}


def ensure_trace_export(home, target=None):
    """Match the home's `config.toml` to the observability toggle: the
    runtime's own trace exporter pointed at Langfuse, or no block at all.

    Returns whether the export block is now present.

    Two rules this must not break. It is *observability only*, so every
    failure is a warning and the derivation runs unchanged. And it shares
    a file with `mcp_overrides`, which fails closed on unparseable TOML -
    so the new text is parsed before it is installed, and installed by
    atomic replace. A crash mid-write cannot leave a half file that
    disables the backend and reports itself as an MCP problem.
    """
    if target is None:
        import observability
        target = observability.otlp_trace_target()
    path = os.path.join(home, CONFIG_FILE)
    try:
        with open(path, encoding='utf-8') as handle:
            existing = handle.read()
    except FileNotFoundError:
        existing = None
    except OSError as exc:
        log.warning('could not read %s (%s); leaving runtime tracing alone',
                    path, exc)
        return False

    text = _without_trace_block(existing or '')
    if target:
        endpoint, headers = target
        head = text.rstrip('\n')
        text = (head + '\n\n' if head.strip() else '') + _trace_block(
            endpoint, headers)
    if existing is None and not text.strip():
        return False                      # nothing to say, no file to create
    if text == existing:
        return bool(target)

    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        # our own block is generated, so this means the rest of the file
        # is broken - say so plainly instead of installing it
        log.warning('%s would not parse after updating the trace-export '
                    'block (%s); leaving it untouched', path, exc)
        return bool(existing and TRACE_BLOCK_BEGIN in existing)
    if not _install(path, text):
        return bool(existing and TRACE_BLOCK_BEGIN in existing)
    return bool(target)


def _install(path, text):
    """Replace `path` atomically, 0600 - the block carries a credential."""
    tmp = path + '.toymath-new'
    try:
        handle = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(handle, 'w', encoding='utf-8') as stream:
            stream.write(text)
        os.replace(tmp, path)
        return True
    except OSError as exc:
        log.warning('could not update %s (%s); runtime tracing unchanged',
                    path, exc)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return False


def _without_trace_block(text):
    """`text` with ToyMath's block removed, everything else intact.

    An opened block with no terminator is our own interrupted write, so it
    is dropped to the end of the file rather than left to be parsed.
    """
    out, skipping = [], False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped == TRACE_BLOCK_BEGIN:
            skipping = True
            continue
        if skipping:
            if stripped == TRACE_BLOCK_END:
                skipping = False
            continue
        out.append(line)
    return ''.join(out)


def _trace_block(endpoint, headers):
    lines = [TRACE_BLOCK_BEGIN, TRACE_BLOCK_NOTE,
             '[otel.trace_exporter.otlp-http]',
             f'endpoint = {_toml_string(endpoint)}',
             'protocol = "json"',
             '',
             '[otel.trace_exporter.otlp-http.headers]']
    lines += [f'{name} = {_toml_string(headers[name])}'
              for name in sorted(headers)]
    lines.append(TRACE_BLOCK_END)
    return '\n'.join(lines) + '\n'


def _toml_string(value):
    escaped = (str(value).replace('\\', '\\\\').replace('"', '\\"')
               .replace('\n', '\\n').replace('\r', '\\r')
               .replace('\t', '\\t'))
    return f'"{escaped}"'


def _configured_mcp_servers(home):
    path = os.path.join(home, CONFIG_FILE)
    try:
        with open(path, 'rb') as handle:
            config = tomllib.load(handle)
    except FileNotFoundError:
        return ()
    except (OSError, tomllib.TOMLDecodeError) as exc:
        # unreadable config means an unknown tool surface; fail closed
        raise DoAgentError(f'the Codex home config {path} could not be read '
                           f'({exc}), so its MCP servers cannot be disabled')
    servers = config.get('mcp_servers')
    return tuple(servers) if isinstance(servers, dict) else ()


# ---------------------------------------------------------------------------
# the kernel-lifetime runtime
# ---------------------------------------------------------------------------

def open_transport(home=None, binary=None):
    """A started app-server transport against the dedicated home."""
    binary = binary or runtime_binary()
    if binary is None:
        require_available()
    import observability
    home, workdir = ensure_home(home=home)
    # written before mcp_overrides reads the same file, so one parse of the
    # final text serves both
    traced = ensure_trace_export(home)
    transport = AppServerTransport(
        binary=binary, home=home, cwd=workdir,
        config_overrides=CONTAINMENT_OVERRIDES + mcp_overrides(home),
        env=dict(TRACE_SAMPLER_ENV) if traced else None,
        trace_carrier=observability.traceparent)
    return transport.start()


def runtime(factory=None):
    """The shared runtime for this kernel, created lazily.

    One process means one login state and immediate cancellation routing.
    A poisoned or dead runtime is replaced rather than reused.
    """
    with _runtime_lock:
        transport = _runtime['transport']
        if transport is not None and not transport.poisoned and (
                getattr(transport, 'running', True)):
            return transport
        if transport is not None:
            close_runtime()
        maker = factory or open_transport
        _runtime['transport'] = maker()
        return _runtime['transport']


def set_runtime(transport):
    """Install a runtime (the offline tests inject their transcript one)."""
    with _runtime_lock:
        _runtime['transport'] = transport
        return transport


def close_runtime():
    with _runtime_lock:
        transport = _runtime['transport']
        _runtime['transport'] = None
    if transport is not None:
        try:
            transport.close()
        except Exception:
            pass


def poison_runtime(reason='unresponsive'):
    with _runtime_lock:
        transport = _runtime['transport']
        _runtime['transport'] = None
    if transport is not None:
        try:
            transport.poison(reason)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# managed authentication (never a raw token)
# ---------------------------------------------------------------------------

def account_status():
    """The account this machine is signed into, or a logged-out status."""
    try:
        return runtime().account_read()
    except (CodexUnavailable, CodexError) as exc:
        raise DoAgentError(f'Codex is not reachable: {exc}')


def require_managed_account(status):
    """Refuse anything but the managed ChatGPT subscription.

    The runtime is happy to run on an API-key or Amazon Bedrock account,
    both of which report `logged_in`. Those bill a different credential -
    possibly an organization's - and this backend exists to spend the
    user's own ChatGPT entitlement. A wrong account fails loudly here
    rather than quietly costing money somewhere else.
    """
    if status.usable:
        return status
    if not status.logged_in:
        raise DoAgentError(
            'no Codex account is signed in on this machine - run `login!` '
            '(or `login! device`), or select the OpenRouter backend')
    raise DoAgentError(
        f'this Codex home is signed in with {status.auth_mode!r} '
        'authentication; the ToyMath Codex backend runs only on a managed '
        'ChatGPT account, so that credential is never spent here. Run '
        '`login! out` and then `login!`, or select the OpenRouter backend')


def login(mode='chatgpt', on_challenge=None, timeout=300.0,
          cancellation=None):
    """Run one managed ChatGPT login and return the resulting status.

    ToyMath sees a login challenge, a completion notification, and an
    account status - never an access or refresh token. The experimental
    externally managed `chatgptAuthTokens` mode is deliberately not
    implemented: ToyMath does not own the user's ChatGPT auth lifecycle.

    An interrupted login is cancelled through `account/login/cancel` so no
    challenge is left pending on the app-server.
    """
    transport = runtime()
    queue = transport.notifications()
    try:
        challenge = transport.login_start(mode)
    except (CodexUnavailable, CodexError) as exc:
        transport.release(queue)
        raise DoAgentError(f'could not start the Codex login: {exc}')
    if on_challenge is not None:
        on_challenge(challenge)
    try:
        if cancellation is not None:
            cancellation.add_listener(
                lambda reason: _cancel_login(transport, challenge.login_id))
        return transport.await_login(challenge.login_id, timeout=timeout,
                                     queue=queue)
    except KeyboardInterrupt:
        _cancel_login(transport, challenge.login_id)
        raise
    except (CodexUnavailable, CodexError) as exc:
        _cancel_login(transport, challenge.login_id)
        raise DoAgentError(f'the Codex login did not complete: {exc}')
    finally:
        transport.release(queue)


def _cancel_login(transport, login_id):
    """Discard a pending challenge, on a deadline of its own.

    This runs on the Stop path, where the ordinary request timeout would
    hold the kernel for a minute. A runtime that will not answer within
    LOGIN_CANCEL_TIMEOUT is not merely slow - it still holds an open
    challenge - so it is poisoned and replaced rather than trusted again.
    """
    try:
        transport.login_cancel(login_id, timeout=LOGIN_CANCEL_TIMEOUT)
    except CodexUnavailable:
        log.warning('the Codex runtime did not acknowledge the login '
                    'cancellation; replacing it')
        poison_runtime('login cancellation was not acknowledged')
    except Exception:          # the challenge is discarded either way
        pass


def logout():
    try:
        transport = runtime()
        transport.logout()
        return transport.account_read()
    except (CodexUnavailable, CodexError) as exc:
        raise DoAgentError(f'could not sign out of Codex: {exc}')


def list_models():
    try:
        return runtime().list_models()
    except (CodexUnavailable, CodexError) as exc:
        raise DoAgentError(f'could not list Codex models: {exc}')


# ---------------------------------------------------------------------------
# tool serialization: the canonical bindings in app-server dialect
# ---------------------------------------------------------------------------

def dynamic_tools(dispatcher):
    """Serialize the canonical bindings as app-server `dynamicTools`.

    Representation conversion only - the name, description, and schema are
    the ones every other backend advertises, so the model cannot see a
    different tool surface depending on who is running it.
    """
    return [{'type': 'function',
             'name': binding.name,
             'description': binding.description,
             'inputSchema': binding.input_schema}
            for binding in dispatcher.bindings.values()]


def expected_model_tools(dispatcher):
    """The exact model-visible tool set this backend will accept.

    The version contract: the canonical ToyMath tools plus the reviewed
    residual native names. A new native tool, an inherited MCP helper, a
    new member of a residual namespace, or a disappearing restriction fails
    this check - and the Codex backend is disabled - until the exception is
    reviewed again.
    """
    return tuple(dispatcher.names) + RESIDUAL_NATIVE_TOOLS


def model_tool_names(tools, prefix=''):
    """Every callable name in an outgoing `tools` array, namespaces opened.

    A namespace entry carries its own `tools` list, and the model calls the
    members, not the container. Comparing container names alone would let a
    tool added INSIDE an accepted namespace through unreviewed, so a member
    is reported as `namespace.member` - recursively, so a namespace nested
    under an accepted member name cannot pass as that member. Nothing is
    dropped: a nameless member is reported by its type, and a namespace
    whose member list is empty or unreadable is reported under its own
    name - either way a name nothing accepted matches, so it fails closed.
    """
    names = []
    for tool in tools or ():
        if not isinstance(tool, dict):
            names.append(prefix + repr(tool))
            continue
        name = prefix + str(tool.get('name') or tool.get('type'))
        members = tool.get('tools')
        if tool.get('type') == 'namespace' or members is not None:
            if isinstance(members, list) and members:
                names.extend(model_tool_names(members, prefix=name + '.'))
                continue
        names.append(name)
    return names


def capture_config_overrides(base_url, key_var='TOYMATH_CAPTURE_KEY'):
    """Runtime overrides that point the model provider at a loopback capture.

    The app-server has no endpoint that reports the complete model-visible
    tool list, so the only way to hold the containment claim to account is
    to look at the request the runtime actually sends. The version-contract
    test starts a local server, runs one turn against it, and compares the
    outgoing `tools` array with `expected_model_tools`.
    """
    return (
        'model="toymath-capture-model"',
        'model_provider="toymath_capture"',
        'model_providers.toymath_capture.name="ToyMath Capture"',
        f'model_providers.toymath_capture.base_url="{base_url}"',
        f'model_providers.toymath_capture.env_key="{key_var}"',
        'model_providers.toymath_capture.wire_api="responses"',
        'model_providers.toymath_capture.requires_openai_auth=false',
        'model_providers.toymath_capture.request_max_retries=0',
        'model_providers.toymath_capture.stream_max_retries=0',
    )


def tool_call_result(dispatcher, params):
    """Answer one `item/tool/call` request.

    The `success` flag is about the transport, not the mathematics. A
    ToyMath record that ran and answered `{"ok": false}` - a refused tactic,
    a provenance error, a check that disagreed - is a *successful* tool
    call whose content lets the model repair. Only an unknown tool, an
    invalid wire shape, or an unexpected handler failure is `success:
    false`.
    """
    if not isinstance(params, dict):
        return _failed('malformed item/tool/call: params must be an object')
    name = params.get('tool')
    if not isinstance(name, str) or not name:
        return _failed('malformed item/tool/call: no tool name')
    namespace = params.get('namespace')
    if namespace:
        return _failed(f'unknown tool namespace {namespace!r}; ToyMath '
                       'exposes only top-level function tools')
    try:
        text = dispatcher.dispatch(name, params.get('arguments'))
    except UnknownToolError:
        return _failed(
            f"'{name}' is not a ToyMath tool. Use only: "
            + ', '.join(dispatcher.names) + '.')
    except ToolArgumentError as exc:
        return _failed(f'{name}: {exc}')
    except Exception as exc:  # pragma: no cover - handler bug
        return _failed(f'{name} failed: {type(exc).__name__}: {exc}')
    return {'success': True,
            'contentItems': [{'type': 'inputText', 'text': text}]}


def _failed(message):
    return {'success': False,
            'contentItems': [{'type': 'inputText', 'text': message}]}


#: What a refused-request 400 about an image actually means. Measured: the
#: model drove `tikz` from inside the runtime's scripting tool and then
#: passed the tool's own reply to the script helper `image(...)`, which
#: appends an image item to the conversation. ToyMath figure tools answer a
#: status record - figure bytes never reach the model - so the appended
#: `image_url` was `{"ok": true, "plots": 1}`, and the provider rejected the
#: next request with `Invalid 'input[0].output[1].image_url'`. The turn is
#: unrepairable from here; what the cell must not show is raw provider JSON.
FIGURE_ATTACH_FAILURE = (
    'the run was ended by the provider, not by the mathematics: the model '
    'attached a ToyMath tool result to the conversation as an image, and '
    'the request became malformed. ToyMath figures are delivered to the '
    'notebook and never returned to the model, so a figure result is status '
    'text rather than an image. Steps already committed stand; re-run the '
    'cell')


def explain_turn_failure(error):
    """Translate a provider refusal ToyMath understands; pass the rest on.

    Only the measured shape is claimed: an `image_url` the provider could
    not read. Anything else keeps its original text - a wrong guess about
    why a run died is worse than the raw message.
    """
    if not error:
        return error
    payload = error if isinstance(error, dict) else None
    if payload is None:
        try:
            payload = json.loads(error)
        except (TypeError, ValueError):
            return error
    if not isinstance(payload, dict):
        return error
    detail = payload.get('error')
    if not isinstance(detail, dict):
        detail = payload
    message = str(detail.get('message') or '')
    param = str(detail.get('param') or '')
    if 'image_url' not in message and 'image_url' not in param:
        return error
    return f'{FIGURE_ATTACH_FAILURE} (provider: {message or param})'


# ---------------------------------------------------------------------------
# backend
# ---------------------------------------------------------------------------

class CodexBackend(object):
    """Runs one instruction through the user's own Codex entitlement."""

    name = 'codex'
    #: provenance depends on step order, and concurrency buys nothing for
    #: this narrow surface
    serialize_tools = True

    def __init__(self, model=None, transport=None, effort=None):
        self.model = model or os.environ.get(MODEL_VAR) or None
        # like the model: ToyMath hard-codes none, and the runtime - not
        # ToyMath - knows which values a model advertises
        self.effort = (effort or os.environ.get(EFFORT_VAR) or '').strip() \
            or None
        self.transport = transport

    def describe_model(self):
        # with no explicit choice, the account's own default is used rather
        # than a model id hard-coded into ToyMath
        model = self.model or 'codex default'
        return f'{model} ({self.effort})' if self.effort else model

    def start(self, request):
        names = tuple(request.dispatcher.names)
        transport = self.transport
        if transport is None:
            require_available()
            transport = runtime()
        require_managed_account(transport.account_read())
        policy = role_policy(names)
        thread = codex_transport.CodexThreadRequest(
            instruction=request.instruction,
            # the same generated policy the dedicated home carries, so the
            # durable and per-thread instructions cannot drift apart
            developer_instructions=policy + '\n\n'
            + request.developer_instructions,
            dynamic_tools=tuple(dynamic_tools(request.dispatcher)),
            model=self.model, effort=self.effort)
        return CodexRunHandle(request, transport, thread).start()


class CodexRunHandle(ThreadedRunHandle):
    """One Codex turn, addressable for interruption and containment."""

    def __init__(self, request, transport, thread):
        super(CodexRunHandle, self).__init__(request, name='toymath-codex')
        self.transport = transport
        self.thread = thread
        self.thread_id = None
        self.turn_id = None
        self.violation = None
        self._trace_context = None

    def run(self):
        import observability
        metadata = dict(self.request.trace_metadata or {})
        metadata.update(backend=CodexBackend.name,
                        model=self.thread.model or 'default',
                        effort=self.thread.effort or 'default')
        with observability.trace_run(self.request.instruction,
                                     metadata=metadata) as span:
            # tool callbacks arrive on transport worker threads, so the
            # tracing context has to travel with them explicitly
            self._trace_context = observability.capture_context()
            outcome = self.transport.run_thread(
                self.thread, on_tool_call=self._tool_call,
                on_native_tool=self._native_tool, on_turn=self._turn_started)
            observability.set_output(span, outcome.final_text or None)
            observability.set_metadata(span, {
                'status': outcome.status,
                'tool_calls': len(outcome.tool_calls),
                'native_tool_calls': list(outcome.native_tool_calls),
            })
            return self._translate(outcome)

    # -- callbacks ---------------------------------------------------------
    def _turn_started(self, thread_id, turn_id):
        with self._lock:
            self.thread_id, self.turn_id = thread_id, turn_id
        if self.cancellation.cancelled:
            # Stop arrived while the thread was still being created
            self.request_cancel(self.cancellation.reason)

    def _tool_call(self, params):
        # The OpenInference instrumentor only sees Agents-SDK runs, so the
        # Codex path emits its own tool observations through the neutral
        # seam. Observability only: a tracing failure never reaches the
        # dispatcher, the ledger, or the oracle.
        import observability
        name = (params or {}).get('tool') if isinstance(params, dict) else None
        with observability.child_span(f'tool:{name or "?"}',
                                      context=self._trace_context,
                                      input=_trace_arguments(params)) as span:
            reply = tool_call_result(self.request.dispatcher, params)
            observability.set_output(span, _trace_output(reply))
            return reply

    def _native_tool(self, name):
        """A residual native tool was invoked. The run is over: interrupt
        the turn, close the session, and discard the final response. The
        steps already committed stay - they were mechanically checked - but
        the run designates nothing."""
        with self._lock:
            if self.violation is None:
                self.violation = name
        self.cancel(CAPABILITY)
        return True

    def _translate(self, outcome):
        metadata = {'thread': outcome.thread_id, 'turn': outcome.turn_id,
                    'tool_calls': list(outcome.tool_calls),
                    'native_tool_calls': list(outcome.native_tool_calls)}
        if self.violation is not None:
            return AgentOutcome(
                status=CAPABILITY_VIOLATION, metadata=metadata,
                error=(f'the model invoked the native {self.violation!r} '
                       'capability, which is outside the ToyMath tool '
                       'surface; the run was interrupted and designates no '
                       'result'))
        if outcome.status == codex_transport.TURN_INTERRUPTED:
            return AgentOutcome(status=INTERRUPTED, metadata=metadata)
        if outcome.status == codex_transport.TURN_FAILED:
            return AgentOutcome(
                status=FAILED, metadata=metadata,
                error=explain_turn_failure(outcome.error)
                or 'the Codex turn failed')
        return AgentOutcome(status=COMPLETED, final_text=outcome.final_text,
                            metadata=metadata)

    # -- cancellation ------------------------------------------------------
    def request_cancel(self, reason=USER):
        with self._lock:
            thread_id, turn_id = self.thread_id, self.turn_id
        try:
            self.transport.interrupt_turn(thread_id, turn_id)
        except Exception:
            log.debug('turn/interrupt failed', exc_info=True)

    def abandon(self, reason=USER):
        """The turn missed its grace deadline. A shared runtime is poisoned
        and terminated; the next command lazily creates a fresh one. The
        session is already closed, so a late message lands nowhere."""
        transport = self.transport
        with _runtime_lock:
            shared = _runtime['transport'] is transport
        if shared:
            poison_runtime(f'cancellation was not acknowledged ({reason})')
        else:
            try:
                transport.close()
            except Exception:
                log.debug('could not close the Codex transport',
                          exc_info=True)


def _json(payload):  # pragma: no cover - debugging convenience
    return json.dumps(payload, ensure_ascii=False, default=str)


_TRACE_LIMIT = 2000


def _trace_arguments(params):
    """Tool arguments for a trace: mathematics, bounded, never credentials."""
    if not isinstance(params, dict):
        return None
    return _json(params.get('arguments'))[:_TRACE_LIMIT]


def _trace_output(reply):
    items = (reply or {}).get('contentItems') or []
    text = ''.join(item.get('text', '') for item in items)
    return text[:_TRACE_LIMIT] or None
