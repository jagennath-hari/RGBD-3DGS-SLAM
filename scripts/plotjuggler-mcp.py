"""Adapt PlotJuggler 4.2.1 discovery replies for Codex's MCP initialization."""

import json
import signal
import subprocess
import sys
import threading


def main():
    process = subprocess.Popen(
        sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1,
    )

    def forward_input():
        try:
            # Forward each line immediately; buffered bulk copies can stall an
            # interactive handshake while waiting for more input.
            for line in sys.stdin:
                process.stdin.write(line)
                process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            process.stdin.close()

    def stop(signum, _frame):
        process.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threading.Thread(target=forward_input, daemon=True).start()
    try:
        for line in process.stdout:
            message = json.loads(line)
            result = message.get("result")
            if (isinstance(result, dict) and "serverInfo" in result
                    and "supportedVersions" in result and "protocolVersion" not in result):
                # PlotJuggler answers server/discover with supportedVersions.
                # Codex 0.172 expects an InitializeResult containing protocolVersion.
                # Retain the discovery fields for clients that understand them.
                for version in ("2025-11-25", "2025-06-18"):
                    if version in result["supportedVersions"]:
                        result["protocolVersion"] = version
                        break
            print(json.dumps(message), flush=True)
        return process.wait()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    sys.exit(main())
