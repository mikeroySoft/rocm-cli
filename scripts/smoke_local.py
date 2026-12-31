#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Run `cargo xtask smoke`, which replaced this script.

Fork-only. The factory gate reads its checks from the `.factory.toml` on `main`,
so a branch is still gated by the old command until the one naming `cargo xtask
smoke` has landed there. Delete this file after that.
"""

import os

os.execvp("cargo", ["cargo", "xtask", "smoke"])
