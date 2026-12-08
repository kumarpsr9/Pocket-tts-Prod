#!/usr/bin/env bash
# Sourced by build.sh and scripts/setup_models.sh.
# cfg KEY [DEFAULT] -> value from the shell environment if set, else from
# $CONFIG_FILE (default: config.onnx.env), else DEFAULT.
# Same precedence as TTSConfig::load(): environment variables override the file.

CONFIG_FILE="${CONFIG_FILE:-config.onnx.env}"

cfg() {
    local key="$1" default="${2:-}" val
    val="${!key:-}"
    if [ -z "$val" ] && [ -f "$CONFIG_FILE" ]; then
        val=$(grep -E "^[[:space:]]*${key}[[:space:]]*=" "$CONFIG_FILE" | tail -n 1 | cut -d= -f2- \
              | sed -e 's/[[:space:]]*#.*$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' \
                    -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/")
    fi
    echo "${val:-$default}"
}
