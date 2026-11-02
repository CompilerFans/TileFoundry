#!/usr/bin/env bash
# 把 ./.codex/langfuse.json 里的 user_id 替换成当前系统用户名

sed -i "s|\"user_id\": *\".*\"|\"user_id\": \"$(id -un)\"|" ./.codex/langfuse.json

git update-index --skip-worktree .codex/langfuse.json
