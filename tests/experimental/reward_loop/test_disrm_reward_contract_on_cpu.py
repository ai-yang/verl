# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from verl.experimental.reward_loop.reward_loop import RewardLoopWorker


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("engine_name", "server_output", "expected_score"),
    [
        ("vllm", {"data": [{"probs": [0.2, 0.8]}]}, 0.8),
        ("sglang", {"data": [{"embedding": [0.2, 0.8]}]}, 0.8),
    ],
)
async def test_disrm_result_matches_agent_loop_reward_contract(engine_name, server_output, expected_score):
    worker = object.__new__(RewardLoopWorker)
    worker.config = SimpleNamespace(
        reward=SimpleNamespace(
            reward_model=SimpleNamespace(
                rollout=SimpleNamespace(name=engine_name),
                model_path="dummy-reward-model",
            )
        )
    )
    worker._preprocess_reward_inputs = AsyncMock(return_value="reward prompt")
    worker._post_request = AsyncMock(return_value=server_output)

    result = await worker.compute_score_disrm(object())

    assert result == {"reward_score": expected_score, "reward_extra_info": {}}
