# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared spawn/wait/stop helpers for robot runtime components.

These orchestrate the lifecycle of subprocess-backed servers (env, vla,
sam3) selected through the ``init_runtime`` contract on
:class:`~rpent.robots.robot_spec.RobotSpec`. Each helper reports state
transitions to a :class:`~rpent.dashboard.events.DashboardEventSink` so
the dashboard UI stays in sync with the actual processes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from rpent.dashboard.events import DashboardEventSink, RuntimeStatusEvent
from rpent.utils.daemon import ProcessDaemon, RpcDaemon
from rpent.utils.rpc import connect_daemon_rpc, wait_for_ready

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient

    RpcTarget = RpcClient | Callable[[str], RpcClient]


def stop_owned_daemons(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
) -> None:
    """Stop owned daemons in reverse insertion order, marking each killed
    component ``pending`` on the dashboard so the UI doesn't keep showing
    ``ready``/``starting`` for processes that no longer exist.
    """
    for component, daemon in reversed(list(daemons.items())):
        try:
            daemon.stop()
        except Exception:
            pass
        dashboard_events.emit(RuntimeStatusEvent(component, "pending"))


def try_spawn_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    spawn_fn: Callable[[], tuple[ProcessDaemon | None, RpcTarget]],
) -> tuple[ProcessDaemon | None, RpcTarget]:
    dashboard_events.emit(RuntimeStatusEvent(component, "starting"))
    try:
        daemon, rpc = spawn_fn()
        if daemon is not None:
            daemons[component] = daemon
        return daemon, rpc
    except Exception as exc:
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(f"[{component}] spawn failed: {exc}") from exc


def try_wait_server(
    daemons: dict[str, ProcessDaemon],
    dashboard_events: DashboardEventSink,
    component: str,
    rpc: RpcTarget,
    daemon: ProcessDaemon | None,
    timeout_s: float,
    *,
    connect_fn: Callable[[RpcClient], Any] | None = None,
):
    resolved_rpc: RpcClient | None = None
    try:
        if callable(rpc):
            if not isinstance(daemon, RpcDaemon):
                raise RuntimeError("deferred RPC factory requires an owned RpcDaemon")
            resolved_rpc = connect_daemon_rpc(
                daemon, client_factory=rpc, timeout_s=timeout_s
            )
        else:
            resolved_rpc = rpc
            wait_for_ready(resolved_rpc, daemon=daemon, timeout_s=timeout_s)
        result = connect_fn(resolved_rpc) if connect_fn is not None else None
    except Exception as exc:
        if resolved_rpc is not None and resolved_rpc is not rpc:
            resolved_rpc.close()
        stop_owned_daemons(daemons, dashboard_events)
        dashboard_events.emit(RuntimeStatusEvent(component, "failed", error=exc))
        raise RuntimeError(
            f"[{component}] wait / client connect failed: {exc}"
        ) from exc
    dashboard_events.emit(RuntimeStatusEvent(component, "ready"))
    return result
